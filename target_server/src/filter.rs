use std::sync::Arc;

use rayon::prelude::*;
use roaring::RoaringBitmap;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::config::{DimSource, MissingPolicy};
use crate::dag::{CompiledDag, DagCandidate};
use crate::inverted::{DimIndex, InvalidReason, ShardIndex};
use crate::pb::service::{FilterDetail, TargetRequest, TargetResponse};
use crate::sharded_index::ShardedIndex;

const SMALL_UNIT_THRESHOLD: usize = 32;

fn lookup_feature<'a>(req: &'a TargetRequest, name: &str, source: DimSource) -> &'a [u64] {
    match source {
        DimSource::User => req
            .user_features
            .get(name)
            .map(|f| f.values.as_slice())
            .unwrap_or(&[]),
        DimSource::Request => req
            .request_features
            .get(name)
            .map(|f| f.values.as_slice())
            .unwrap_or(&[]),
        DimSource::Auto => {
            if let Some(f) = req.user_features.get(name) {
                if !f.values.is_empty() {
                    return f.values.as_slice();
                }
            }
            req.request_features
                .get(name)
                .map(|f| f.values.as_slice())
                .unwrap_or(&[])
        }
    }
}

#[inline]
fn unit_passes_include(dim: &DimIndex, udoc: u32, values: &[u64]) -> bool {
    if dim.restricted.is_empty() {
        return true;
    }
    if values.is_empty() {
        return !dim.restricted.contains(udoc);
    }
    // 优先使用预并入 no_include 的密集槽位
    if values.len() == 1 && dim.include.is_premerged() {
        if let Some(eff) = dim.include.get_effective(values[0]) {
            return eff.contains(udoc);
        }
    }
    if dim.no_include.contains(udoc) {
        return true;
    }
    for &v in values {
        if let Some(bm) = dim.include.get_raw(v) {
            if bm.contains(udoc) {
                return true;
            }
        }
    }
    false
}

#[inline]
fn unit_hits_exclude(dim: &DimIndex, udoc: u32, values: &[u64]) -> bool {
    if values.is_empty() || dim.exclude.is_empty() {
        return false;
    }
    for &v in values {
        if let Some(bm) = dim.exclude.get(&v) {
            if bm.contains(udoc) {
                return true;
            }
        }
    }
    false
}

struct ShardFilterOut {
    candidates: Vec<DagCandidate>,
    rejected: Vec<(usize, u64, String)>, // (orig_idx, creative_id, reason)
    build_ts_ms: i64,
}

fn filter_shard(
    shard: &ShardIndex,
    items: &[(usize, u64)],
    req: &TargetRequest,
    debug: bool,
) -> ShardFilterOut {
    let mut rejected = Vec::new();
    // 暂存通过实时逻辑校验的 (orig_idx, creative_doc, unit_doc)
    let mut alive_crs: Vec<(usize, u32, u32)> = Vec::with_capacity(items.len());
    let mut unique_units: SmallVec<[u32; 32]> = SmallVec::new();
    let mut unit_seen: FxHashSet<u32> = FxHashSet::default();

    for &(orig_idx, cid) in items {
        let Some(&cdoc) = shard.creative_id_to_doc.get(&cid) else {
            if debug {
                rejected.push((orig_idx, cid, "NOT_FOUND".to_string()));
            }
            continue;
        };
        let cr_reason = shard.creative_live_reason(cdoc);
        if cr_reason != InvalidReason::Valid {
            if debug {
                rejected.push((orig_idx, cid, cr_reason.as_str().to_string()));
            }
            continue;
        }
        let udoc = shard.creatives[cdoc as usize].unit_doc;
        if udoc == u32::MAX {
            if debug {
                rejected.push((orig_idx, cid, InvalidReason::Orphan.as_str().to_string()));
            }
            continue;
        }
        let u_reason = shard.unit_live_reason(udoc);
        if u_reason != InvalidReason::Valid {
            if debug {
                rejected.push((orig_idx, cid, u_reason.as_str().to_string()));
            }
            continue;
        }
        alive_crs.push((orig_idx, cdoc, udoc));
        if unit_seen.insert(udoc) {
            unique_units.push(udoc);
        }
    }

    if unique_units.is_empty() {
        return ShardFilterOut {
            candidates: Vec::new(),
            rejected,
            build_ts_ms: shard.build_ts_ms,
        };
    }

    // 自适应路径：小候选集跳过 RoaringBitmap 构建，直接 contains 判断
    let mut unit_fail_reason: FxHashMap<u32, String> = FxHashMap::default();
    let surviving_units: FxHashSet<u32> = if unique_units.len() <= SMALL_UNIT_THRESHOLD {
        let mut alive = unique_units;
        for &dim_id in &shard.dim_order {
            if alive.is_empty() {
                break;
            }
            let dim = &shard.dims[dim_id];
            let values = lookup_feature(req, dim.name, dim.source);
            let missing = values.is_empty();
            if missing && dim.missing == MissingPolicy::Pass {
                continue;
            }
            let mut next = SmallVec::<[u32; 32]>::new();
            for udoc in alive {
                if !unit_passes_include(dim, udoc, values) {
                    if debug {
                        unit_fail_reason
                            .entry(udoc)
                            .or_insert_with(|| format!("DIM_INCLUDE:{}", dim.name));
                    }
                    continue;
                }
                if !missing && unit_hits_exclude(dim, udoc, values) {
                    if debug {
                        unit_fail_reason
                            .entry(udoc)
                            .or_insert_with(|| format!("DIM_EXCLUDE:{}", dim.name));
                    }
                    continue;
                }
                next.push(udoc);
            }
            alive = next;
        }
        alive.into_iter().collect()
    } else {
        let mut result = RoaringBitmap::new();
        for &udoc in &unique_units {
            result.insert(udoc);
        }
        for &dim_id in &shard.dim_order {
            if result.is_empty() {
                break;
            }
            let dim = &shard.dims[dim_id];
            let values = lookup_feature(req, dim.name, dim.source);
            let missing = values.is_empty();
            if missing && dim.missing == MissingPolicy::Pass {
                continue;
            }

            if !dim.restricted.is_empty() {
                // 单值预并入快路径：无 debug 时单次原地 `result &= eff`，零临时分配
                if values.len() == 1 && dim.include.is_premerged() {
                    if let Some(eff) = dim.include.get_effective(values[0]) {
                        if debug {
                            let removed = &result - eff;
                            for udoc in removed.iter() {
                                unit_fail_reason
                                    .entry(udoc)
                                    .or_insert_with(|| format!("DIM_INCLUDE:{}", dim.name));
                            }
                        }
                        result &= eff;
                    } else {
                        let pass = &result & &dim.no_include;
                        if debug {
                            let removed = &result - &pass;
                            for udoc in removed.iter() {
                                unit_fail_reason
                                    .entry(udoc)
                                    .or_insert_with(|| format!("DIM_INCLUDE:{}", dim.name));
                            }
                        }
                        result = pass;
                    }
                } else {
                    let mut pass = &result & &dim.no_include;
                    if !missing {
                        for &v in values {
                            if let Some(posting) = dim.include.get_raw(v) {
                                pass |= &result & posting;
                            }
                        }
                    }
                    if debug {
                        let removed = &result - &pass;
                        for udoc in removed.iter() {
                            unit_fail_reason
                                .entry(udoc)
                                .or_insert_with(|| format!("DIM_INCLUDE:{}", dim.name));
                        }
                    }
                    result = pass;
                }
            }

            if result.is_empty() {
                break;
            }

            if !missing && !dim.exclude.is_empty() {
                for &v in values {
                    if let Some(posting) = dim.exclude.get(&v) {
                        if debug {
                            let removed = &result & posting;
                            for udoc in removed.iter() {
                                unit_fail_reason
                                    .entry(udoc)
                                    .or_insert_with(|| format!("DIM_EXCLUDE:{}", dim.name));
                            }
                        }
                        result -= posting;
                        if result.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
        result.iter().collect()
    };

    let mut candidates = Vec::with_capacity(alive_crs.len());
    for (orig_idx, cdoc, udoc) in alive_crs {
        let cr = &shard.creatives[cdoc as usize];
        if surviving_units.contains(&udoc) {
            let u = &shard.units[udoc as usize];
            candidates.push(DagCandidate {
                creative_id: cr.creative_id,
                orig_idx,
                creative_type: cr.creative_type,
                width: cr.width,
                height: cr.height,
                unit_id: u.unit_id,
                campaign_id: u.campaign_id,
                account_id: u.account_id,
                industry_id: u.industry_id,
                bid: u.bid,
            });
        } else if debug {
            let reason = unit_fail_reason
                .get(&udoc)
                .cloned()
                .unwrap_or_else(|| "UNKNOWN".to_string());
            rejected.push((orig_idx, cr.creative_id, reason));
        }
    }

    ShardFilterOut {
        candidates,
        rejected,
        build_ts_ms: shard.build_ts_ms,
    }
}

/// 在线请求处理全流程（运行于独立 `rayon` 计算线程池，不阻塞 Tokio 网络线程）：
/// 1. 候选创意去重并按路由表分发到相关逻辑分片；
/// 2. 分片内执行实时逻辑开关 (`AtomicU8`) + 单元粒度倒排定向过滤（多片自动 `rayon` 并行）；
/// 3. 通过的创意携带 SOA 元信息进入 `petgraph + rayon` 业务过滤 DAG；
/// 4. 合并返回结果（debug 模式下按请求原始顺序输出原因）。
pub fn filter_request(
    index: &ShardedIndex,
    dag: &CompiledDag,
    req: &TargetRequest,
) -> TargetResponse {
    let debug = req.debug;
    let router = index.load_router();
    let num_shards = index.num_shards();
    let mut by_shard: Vec<Vec<(usize, u64)>> = (0..num_shards).map(|_| Vec::new()).collect();
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let mut all_rejected: Vec<(usize, u64, String)> = Vec::new();
    let mut orig_cid: FxHashMap<usize, u64> = FxHashMap::default();

    for (orig_idx, &cid) in req.candidate_ids.iter().enumerate() {
        if !seen.insert(cid) {
            continue;
        }
        if debug {
            orig_cid.insert(orig_idx, cid);
        }
        match router.get(&cid) {
            Some(&sid) => {
                by_shard[sid as usize].push((orig_idx, cid));
            }
            None => {
                if debug {
                    all_rejected.push((orig_idx, cid, "NOT_FOUND".to_string()));
                }
            }
        }
    }

    let active_shards: Vec<(usize, Vec<(usize, u64)>)> = by_shard
        .into_iter()
        .enumerate()
        .filter(|(_, items)| !items.is_empty())
        .collect();

    let shard_outs: Vec<ShardFilterOut> =
        if active_shards.len() > 1 && req.candidate_ids.len() >= 64 {
            active_shards
                .par_iter()
                .map(|(sid, items)| {
                    let shard: Arc<ShardIndex> = index.load_shard(*sid);
                    filter_shard(&shard, items, req, debug)
                })
                .collect()
        } else {
            active_shards
                .iter()
                .map(|(sid, items)| {
                    let shard: Arc<ShardIndex> = index.load_shard(*sid);
                    filter_shard(&shard, items, req, debug)
                })
                .collect()
        };

    let mut dag_candidates = Vec::new();
    let mut max_build_ts = 0i64;
    for out in shard_outs {
        if out.build_ts_ms > max_build_ts {
            max_build_ts = out.build_ts_ms;
        }
        dag_candidates.extend(out.candidates);
        if debug {
            all_rejected.extend(out.rejected);
        }
    }

    // 保持候选集原始顺序进入业务过滤 DAG
    dag_candidates.sort_unstable_by_key(|c| c.orig_idx);

    let (passed_ids, dag_rejected) = dag.execute(&dag_candidates, req, debug);

    let filtered = if debug {
        for (orig_idx, reason) in dag_rejected {
            let cid = orig_cid.get(&orig_idx).copied().unwrap_or(0);
            all_rejected.push((orig_idx, cid, reason.to_string()));
        }
        all_rejected.sort_unstable_by_key(|(orig_idx, _, _)| *orig_idx);
        all_rejected
            .into_iter()
            .map(|(_, creative_id, reason)| FilterDetail {
                creative_id,
                reason,
            })
            .collect()
    } else {
        Vec::new()
    };

    TargetResponse {
        request_id: req.request_id.clone(),
        passed_ids,
        filtered,
        index_version: index.index_version(),
        index_build_ts_ms: max_build_ts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DagConfig, DimConfig, DimRegistry};
    use crate::forward::ForwardIndex;
    use crate::inverted::now_unix_ms;
    use crate::pb::model::{
        update_message::Record, Account, AuditStatus, Campaign, Creative, OpType, Status,
        TableType, Target, Unit, UpdateMessage,
    };
    use crate::pb::service::FeatureValues;
    use std::collections::HashMap;
    use std::time::Duration;

    fn fv(vals: &[u64]) -> FeatureValues {
        FeatureValues {
            values: vals.to_vec(),
        }
    }

    fn make_pool() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
    }

    fn fixture_forward(now_ms: i64) -> ForwardIndex {
        let fwd = ForwardIndex::new();
        fwd.upsert_account(Account {
            account_id: 1,
            status: Status::Enabled as i32,
            name: "acc_ok".into(),
            industry_id: 2,
            balance: 100_000,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_account(Account {
            account_id: 2,
            status: Status::Enabled as i32,
            name: "acc_empty".into(),
            industry_id: 9,
            balance: 0,
            version: 1,
            ..Default::default()
        });

        fwd.upsert_campaign(Campaign {
            campaign_id: 10,
            account_id: 1,
            status: Status::Enabled as i32,
            name: "camp_ok".into(),
            begin_time: now_ms - 10_000,
            end_time: now_ms + 60_000,
            daily_budget: 10_000,
            today_cost: 1_000,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_campaign(Campaign {
            campaign_id: 11,
            account_id: 1,
            status: Status::Enabled as i32,
            name: "camp_future".into(),
            begin_time: now_ms + 30_000,
            end_time: now_ms + 90_000,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_campaign(Campaign {
            campaign_id: 12,
            account_id: 2,
            status: Status::Enabled as i32,
            name: "camp_no_balance".into(),
            version: 1,
            ..Default::default()
        });
        fwd.upsert_campaign(Campaign {
            campaign_id: 13,
            account_id: 1,
            status: Status::Enabled as i32,
            name: "camp_exhausted".into(),
            daily_budget: 5_000,
            today_cost: 5_000,
            version: 1,
            ..Default::default()
        });

        fwd.upsert_target(Target {
            target_id: 1,
            age: vec![3, 4],
            region: vec![1, 2],
            interest: vec![100, 101],
            exclude_interest: vec![101],
            weekday: vec![6, 7],
            version: 1,
            ..Default::default()
        });

        fwd.upsert_unit(Unit {
            unit_id: 100,
            campaign_id: 10,
            status: Status::Enabled as i32,
            name: "u_t1".into(),
            target_id: 1,
            bid: 500,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 101,
            campaign_id: 10,
            status: Status::Enabled as i32,
            name: "u_open".into(),
            target_id: 0,
            bid: 300,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 102,
            campaign_id: 10,
            status: Status::Enabled as i32,
            name: "u_miss_t".into(),
            target_id: 999,
            bid: 100,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 103,
            campaign_id: 10,
            status: Status::Paused as i32,
            name: "u_paused".into(),
            bid: 100,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 104,
            campaign_id: 11,
            status: Status::Enabled as i32,
            name: "u_future".into(),
            bid: 100,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 105,
            campaign_id: 12,
            status: Status::Enabled as i32,
            name: "u_no_bal".into(),
            bid: 100,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 106,
            campaign_id: 13,
            status: Status::Enabled as i32,
            name: "u_camp_ex".into(),
            bid: 100,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_unit(Unit {
            unit_id: 107,
            campaign_id: 10,
            status: Status::Enabled as i32,
            name: "u_unit_ex".into(),
            daily_budget: 2000,
            today_cost: 2500,
            bid: 100,
            version: 1,
            ..Default::default()
        });

        let approved = AuditStatus::AuditApproved as i32;
        for cid in [1u64, 2] {
            fwd.upsert_creative(Creative {
                creative_id: cid,
                unit_id: 100,
                status: Status::Enabled as i32,
                audit_status: approved,
                creative_type: 1,
                width: 640,
                height: 360,
                version: 1,
                ..Default::default()
            });
        }
        fwd.upsert_creative(Creative {
            creative_id: 3,
            unit_id: 101,
            status: Status::Enabled as i32,
            audit_status: approved,
            creative_type: 2,
            width: 300,
            height: 250,
            version: 1,
            ..Default::default()
        });
        for (cid, uid) in [
            (4u64, 102u64),
            (5, 103),
            (6, 9999),
            (7, 104),
            (8, 105),
            (9, 106),
            (10, 107),
        ] {
            fwd.upsert_creative(Creative {
                creative_id: cid,
                unit_id: uid,
                status: Status::Enabled as i32,
                audit_status: approved,
                version: 1,
                ..Default::default()
            });
        }
        fwd.upsert_creative(Creative {
            creative_id: 11,
            unit_id: 101,
            status: Status::Enabled as i32,
            audit_status: AuditStatus::AuditPending as i32,
            version: 1,
            ..Default::default()
        });

        fwd
    }

    fn fixture_registry() -> Arc<DimRegistry> {
        Arc::new(DimRegistry::from_configs(&[
            DimConfig {
                name: "age".into(),
                source: DimSource::User,
                missing: MissingPolicy::Strict,
            },
            DimConfig {
                name: "region".into(),
                source: DimSource::User,
                missing: MissingPolicy::Strict,
            },
            DimConfig {
                name: "interest".into(),
                source: DimSource::User,
                missing: MissingPolicy::Pass,
            },
            DimConfig {
                name: "crowd".into(),
                source: DimSource::User,
                missing: MissingPolicy::Strict,
            },
            DimConfig {
                name: "os".into(),
                source: DimSource::Auto,
                missing: MissingPolicy::Strict,
            },
        ]))
    }

    fn reason_map(resp: &TargetResponse) -> HashMap<u64, String> {
        resp.filtered
            .iter()
            .map(|d| (d.creative_id, d.reason.clone()))
            .collect()
    }

    #[test]
    fn logical_reasons_targeting_and_dag() {
        let now = 1_000_000;
        let fwd = fixture_forward(now);
        let reg = fixture_registry();
        let pool = make_pool();
        let idx = ShardedIndex::build_all(
            &fwd,
            reg,
            4,
            Duration::from_millis(50),
            128,
            &pool,
            now,
        );
        let dag = CompiledDag::compile(&DagConfig::default()).unwrap();

        let mut user = HashMap::new();
        user.insert("age".into(), fv(&[3]));
        user.insert("region".into(), fv(&[2]));
        user.insert("interest".into(), fv(&[100]));
        let mut req_f = HashMap::new();
        req_f.insert("weekday".into(), fv(&[6]));

        let req = TargetRequest {
            request_id: "r1".into(),
            candidate_ids: vec![3, 1, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11, 999],
            user_features: user,
            request_features: req_f,
            debug: true,
            ..Default::default()
        };
        let resp = filter_request(&idx, &dag, &req);
        assert_eq!(resp.passed_ids, vec![3, 1, 2]);
        let rm = reason_map(&resp);
        assert_eq!(rm.get(&4).map(String::as_str), Some("TARGET_MISSING"));
        assert_eq!(rm.get(&5).map(String::as_str), Some("STATUS_UNIT"));
        assert_eq!(rm.get(&6).map(String::as_str), Some("ORPHAN"));
        assert_eq!(rm.get(&7).map(String::as_str), Some("OUT_OF_SCHEDULE"));
        assert_eq!(rm.get(&8).map(String::as_str), Some("ACCOUNT_NO_BALANCE"));
        assert_eq!(
            rm.get(&9).map(String::as_str),
            Some("CAMPAIGN_BUDGET_EXHAUSTED")
        );
        assert_eq!(
            rm.get(&10).map(String::as_str),
            Some("UNIT_BUDGET_EXHAUSTED")
        );
        assert_eq!(
            rm.get(&11).map(String::as_str),
            Some("CREATIVE_NOT_APPROVED")
        );
        assert_eq!(rm.get(&999).map(String::as_str), Some("NOT_FOUND"));

        // 叠加业务 DAG：min_bid=400 淘汰创意 3 (bid=300)
        let mut req_biz = req.clone();
        req_biz.min_bid = 400;
        let resp_biz = filter_request(&idx, &dag, &req_biz);
        assert_eq!(resp_biz.passed_ids, vec![1, 2]);
        assert_eq!(
            reason_map(&resp_biz).get(&3).map(String::as_str),
            Some("BIZ_BELOW_MIN_BID")
        );
    }

    #[test]
    fn live_kill_switch_and_incremental_target_patch() {
        let now = now_unix_ms();
        let fwd = fixture_forward(now);
        let reg = fixture_registry();
        let pool = make_pool();
        let idx = ShardedIndex::build_all(
            &fwd,
            Arc::clone(&reg),
            4,
            Duration::from_millis(50),
            128,
            &pool,
            now,
        );
        let dag = CompiledDag::compile(&DagConfig::default()).unwrap();

        let mut user = HashMap::new();
        user.insert("age".into(), fv(&[3]));
        user.insert("region".into(), fv(&[1]));
        user.insert("interest".into(), fv(&[100]));
        let mut req_f = HashMap::new();
        req_f.insert("weekday".into(), fv(&[6]));
        let req = TargetRequest {
            request_id: "live".into(),
            candidate_ids: vec![1, 2, 3],
            user_features: user,
            request_features: req_f,
            debug: true,
            ..Default::default()
        };
        assert_eq!(filter_request(&idx, &dag, &req).passed_ids, vec![1, 2, 3]);

        // 第 1 层更新：暂停创意 2，不调用 sync_dirty_shards 也应立即生效！
        idx.apply_update_and_notify(
            &fwd,
            UpdateMessage {
                op: OpType::OpUpsert as i32,
                table: TableType::TableCreative as i32,
                id: 2,
                version: 2,
                record: Some(Record::Creative(Creative {
                    creative_id: 2,
                    unit_id: 100,
                    status: Status::Paused as i32,
                    audit_status: AuditStatus::AuditApproved as i32,
                    version: 2,
                    ..Default::default()
                })),
            },
        )
        .unwrap();
        let resp_killed = filter_request(&idx, &dag, &req);
        assert_eq!(resp_killed.passed_ids, vec![1, 3]);
        assert_eq!(
            reason_map(&resp_killed).get(&2).map(String::as_str),
            Some("STATUS_CREATIVE")
        );

        // 第 2 层更新：连续两次修改 Target 1（age {3,4} -> {5} -> {3}），验证双 buffer 原地 patch
        idx.apply_update_and_notify(
            &fwd,
            UpdateMessage {
                op: OpType::OpUpsert as i32,
                table: TableType::TableTarget as i32,
                id: 1,
                version: 2,
                record: Some(Record::Target(Target {
                    target_id: 1,
                    age: vec![5],
                    region: vec![1, 2],
                    interest: vec![100],
                    weekday: vec![6, 7],
                    version: 2,
                    ..Default::default()
                })),
            },
        )
        .unwrap();
        idx.sync_dirty_shards(&fwd, now).unwrap();
        let resp_t2 = filter_request(&idx, &dag, &req);
        assert_eq!(resp_t2.passed_ids, vec![3]);
        assert_eq!(
            reason_map(&resp_t2).get(&1).map(String::as_str),
            Some("DIM_INCLUDE:age")
        );

        idx.apply_update_and_notify(
            &fwd,
            UpdateMessage {
                op: OpType::OpUpsert as i32,
                table: TableType::TableTarget as i32,
                id: 1,
                version: 3,
                record: Some(Record::Target(Target {
                    target_id: 1,
                    age: vec![3],
                    region: vec![1, 2],
                    interest: vec![100],
                    weekday: vec![6, 7],
                    version: 3,
                    ..Default::default()
                })),
            },
        )
        .unwrap();
        let (patched, _) = idx.sync_dirty_shards(&fwd, now).unwrap();
        assert_eq!(patched, 1, "第二次 Target 更新应走原地增量 patch 路径");
        assert_eq!(filter_request(&idx, &dag, &req).passed_ids, vec![1, 3]);
    }

    #[test]
    fn small_and_bitmap_paths_produce_identical_results() {
        let now = 1_000_000;
        let fwd = ForwardIndex::new();
        fwd.upsert_account(Account {
            account_id: 1,
            status: Status::Enabled as i32,
            balance: 100_000,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_campaign(Campaign {
            campaign_id: 10,
            account_id: 1,
            status: Status::Enabled as i32,
            version: 1,
            ..Default::default()
        });
        // 创建 80 个单元（> SMALL_UNIT_THRESHOLD=32）确保触发 RoaringBitmap 路径
        let mut all_ids = Vec::new();
        for i in 1..=80u64 {
            fwd.upsert_target(Target {
                target_id: i,
                age: if i % 2 == 0 { vec![3] } else { vec![5] },
                region: vec![1, 2],
                exclude_region: if i % 4 == 0 { vec![1] } else { vec![] },
                version: 1,
                ..Default::default()
            });
            fwd.upsert_unit(Unit {
                unit_id: i,
                campaign_id: 10,
                status: Status::Enabled as i32,
                target_id: i,
                bid: 100,
                version: 1,
                ..Default::default()
            });
            fwd.upsert_creative(Creative {
                creative_id: i,
                unit_id: i,
                status: Status::Enabled as i32,
                audit_status: AuditStatus::AuditApproved as i32,
                version: 1,
                ..Default::default()
            });
            all_ids.push(i);
        }

        let reg = fixture_registry();
        let pool = make_pool();
        // 1 个分片：80 个单元全部在同一分片 -> 触发 RoaringBitmap 路径
        let idx_bm = ShardedIndex::build_all(&fwd, Arc::clone(&reg), 1, Duration::from_millis(50), 64, &pool, now);
        // 4 个分片：每片 20 个单元 -> 触发 SmallVec 无位图快路径
        let idx_sm = ShardedIndex::build_all(&fwd, reg, 4, Duration::from_millis(50), 64, &pool, now);
        let dag = CompiledDag::compile(&DagConfig::default()).unwrap();

        let mut user = HashMap::new();
        user.insert("age".into(), fv(&[3]));
        user.insert("region".into(), fv(&[1]));
        let req = TargetRequest {
            candidate_ids: all_ids,
            user_features: user,
            debug: true,
            ..Default::default()
        };
        let r_bm = filter_request(&idx_bm, &dag, &req);
        let r_sm = filter_request(&idx_sm, &dag, &req);
        assert_eq!(r_bm.passed_ids.len(), 20); // 偶数且非 4 的倍数
        assert_eq!(r_bm.passed_ids, r_sm.passed_ids);
        assert_eq!(r_bm.filtered, r_sm.filtered);
    }
}
