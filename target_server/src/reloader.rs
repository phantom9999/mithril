use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwap;
use parking_lot::Mutex;
use tracing::{info, warn};

use crate::forward::{DeltaRing, ForwardIndex};
use crate::metrics::Metrics;
use crate::pb::model::SnapshotMeta;
use crate::sharded_index::ShardedIndex;
use crate::snapshot;
use crate::updater::apply_update;

/// 2 小时周期全量快照滚动热切换器：
/// 1. 在后台独立 `staging ForwardIndex` 加载新全量，绝不原地清空线上正排；
/// 2. 回放加载期间进入 `DeltaRing` 的实时增量（版本幂等）；
/// 3. 原子切换 `forward: ArcSwap<ForwardIndex>`，并二次补回切换瞬间的尾增量；
/// 4. 调用 `ShardedIndex::rolling_full_reload` 逐片滚动重建倒排，峰值额外内存仅 `1 / num_shards`。
pub struct FullReloader {
    forward: Arc<ArcSwap<ForwardIndex>>,
    index: Arc<ShardedIndex>,
    delta_ring: Arc<DeltaRing>,
    metrics: Arc<Metrics>,
    reload_lock: Mutex<()>,
}

impl FullReloader {
    pub fn new(
        forward: Arc<ArcSwap<ForwardIndex>>,
        index: Arc<ShardedIndex>,
        delta_ring: Arc<DeltaRing>,
        metrics: Arc<Metrics>,
    ) -> Self {
        Self {
            forward,
            index,
            delta_ring,
            metrics,
            reload_lock: Mutex::new(()),
        }
    }

    pub fn reload_from_file(&self, path: &Path, now_ms: i64) -> Result<Option<SnapshotMeta>> {
        let _guard = self.reload_lock.lock();
        let replay_from_seq = self.delta_ring.current_seq();

        let staging = ForwardIndex::new();
        let meta = snapshot::load(path, &staging)?;

        // 第 1 次回放：回放 DeltaRing 中保留的近期实时增量（幂等版本校验），
        // 避免新全量快照导出时间略早于已应用增量时出现数据回退。
        let seq_before_swap = self.delta_ring.current_seq();
        let (deltas1, _truncated) = self.delta_ring.since(0);
        if seq_before_swap > replay_from_seq {
            let (_, load_window_truncated) = self.delta_ring.since(replay_from_seq);
            if load_window_truncated {
                warn!(
                    replay_from_seq,
                    "全量加载窗口期间 DeltaRing 发生截断，建议增大 delta_ring_capacity"
                );
            }
        }
        for msg in deltas1 {
            if let Err(e) = apply_update(&staging, msg) {
                warn!(error = %e, "回放增量到 staging 正排失败");
            }
        }

        // 原子切换主正排句柄
        let new_fwd = Arc::new(staging);
        self.forward.store(Arc::clone(&new_fwd));

        // 第 2 次回放：补齐第 1 次回放与 store 之间极短窗口的尾增量（版本幂等）
        let (deltas2, _) = self.delta_ring.since(seq_before_swap);
        for msg in deltas2 {
            if let Err(e) = apply_update(&new_fwd, msg) {
                warn!(error = %e, "补回尾增量到新正排失败");
            }
        }

        let rebuilt_shards = self.index.rolling_full_reload(&new_fwd, now_ms)?;
        self.metrics
            .full_reload_count
            .fetch_add(1, Ordering::Relaxed);
        info!(
            path = %path.display(),
            rebuilt_shards,
            valid_creatives = self.index.aggregate_stats().valid_creative_count,
            "全量快照滚动热切换完成"
        );
        Ok(meta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DagConfig, DimRegistry};
    use crate::dag::CompiledDag;
    use crate::filter::filter_request;
    use crate::pb::model::{
        update_message::Record, Account, AuditStatus, Campaign, Creative, OpType, Status,
        TableType, Unit, UpdateMessage,
    };
    use crate::pb::service::TargetRequest;
    use crate::snapshot::SnapshotData;
    use std::time::Duration;

    #[test]
    fn full_reload_preserves_concurrent_deltas_and_rolls_shards() {
        let dir = std::env::temp_dir().join(format!(
            "target_server_reload_test_{}",
            std::process::id()
        ));
        let path_v2 = dir.join("snapshot_v2.pb");
        let now = 1_000_000;

        let fwd_v1 = ForwardIndex::new();
        fwd_v1.upsert_account(Account {
            account_id: 1,
            status: Status::Enabled as i32,
            balance: 100_000,
            version: 1,
            ..Default::default()
        });
        fwd_v1.upsert_campaign(Campaign {
            campaign_id: 10,
            account_id: 1,
            status: Status::Enabled as i32,
            version: 1,
            ..Default::default()
        });
        fwd_v1.upsert_unit(Unit {
            unit_id: 100,
            campaign_id: 10,
            status: Status::Enabled as i32,
            bid: 100,
            version: 1,
            ..Default::default()
        });
        fwd_v1.upsert_creative(Creative {
            creative_id: 1,
            unit_id: 100,
            status: Status::Enabled as i32,
            audit_status: AuditStatus::AuditApproved as i32,
            version: 1,
            ..Default::default()
        });

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let dims = Arc::new(DimRegistry::default());
        let index = Arc::new(ShardedIndex::build_all(
            &fwd_v1,
            dims,
            4,
            Duration::from_millis(50),
            64,
            &pool,
            now,
        ));
        let forward = Arc::new(ArcSwap::from_pointee(fwd_v1));
        let delta_ring = Arc::new(DeltaRing::new(64));
        let metrics = Arc::new(Metrics::new());
        let reloader = FullReloader::new(
            Arc::clone(&forward),
            Arc::clone(&index),
            Arc::clone(&delta_ring),
            Arc::clone(&metrics),
        );

        // 先构造快照 v2（unit 100 bid=200 v=2，新增 unit 101 / creative 2 v=2）
        let v2_data = SnapshotData {
            meta: None,
            accounts: vec![Account {
                account_id: 1,
                status: Status::Enabled as i32,
                balance: 100_000,
                version: 2,
                ..Default::default()
            }],
            campaigns: vec![Campaign {
                campaign_id: 10,
                account_id: 1,
                status: Status::Enabled as i32,
                version: 2,
                ..Default::default()
            }],
            units: vec![
                Unit {
                    unit_id: 100,
                    campaign_id: 10,
                    status: Status::Enabled as i32,
                    bid: 200,
                    version: 2,
                    ..Default::default()
                },
                Unit {
                    unit_id: 101,
                    campaign_id: 10,
                    status: Status::Enabled as i32,
                    bid: 300,
                    version: 2,
                    ..Default::default()
                },
            ],
            creatives: vec![
                Creative {
                    creative_id: 1,
                    unit_id: 100,
                    status: Status::Enabled as i32,
                    audit_status: AuditStatus::AuditApproved as i32,
                    version: 2,
                    ..Default::default()
                },
                Creative {
                    creative_id: 2,
                    unit_id: 101,
                    status: Status::Enabled as i32,
                    audit_status: AuditStatus::AuditApproved as i32,
                    version: 2,
                    ..Default::default()
                },
            ],
            targets: vec![],
        };
        snapshot::write(&path_v2, &v2_data).unwrap();

        // 模拟一条高版本实时增量（unit 100 version=10, bid=999）先写入 DeltaRing + 线上正排
        let hot_msg = UpdateMessage {
            op: OpType::OpUpsert as i32,
            table: TableType::TableUnit as i32,
            id: 100,
            version: 10,
            record: Some(Record::Unit(Unit {
                unit_id: 100,
                campaign_id: 10,
                status: Status::Enabled as i32,
                bid: 999,
                version: 10,
                ..Default::default()
            })),
        };
        delta_ring.push(hot_msg.clone());
        let _ = index.apply_update_and_notify(&forward.load(), hot_msg);
        reloader.reload_from_file(&path_v2, now).unwrap();

        let dag = CompiledDag::compile(&DagConfig::default()).unwrap();
        let resp = filter_request(
            &index,
            &dag,
            &TargetRequest {
                candidate_ids: vec![1, 2],
                min_bid: 500, // 只有保留了 bid=999 的创意 1 能通过！
                debug: true,
                ..Default::default()
            },
        );
        assert_eq!(resp.passed_ids, vec![1]);
        assert_eq!(resp.filtered[0].creative_id, 2);
        assert_eq!(resp.filtered[0].reason, "BIZ_BELOW_MIN_BID");
        assert_eq!(metrics.full_reload_count.load(Ordering::Relaxed), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
