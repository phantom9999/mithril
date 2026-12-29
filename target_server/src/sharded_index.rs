use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use arc_swap::ArcSwap;
use parking_lot::Mutex;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::config::DimRegistry;
use crate::double_buffer::DoubleBuffer;
use crate::forward::{shard_of, ApplyResult, ForwardIndex};
use crate::inverted::{build_shard_into, patch_target, InvalidReason, ShardIndex};
use crate::pb::model::{
    update_message::Record, AuditStatus, OpType, Status, TableType, Target, UpdateMessage,
};
use crate::updater::apply_update;

/// 分片级增量变更记录（目前覆盖 `Target` 原地 patch）。
#[derive(Debug, Clone)]
pub struct TargetPatch {
    pub seq: u64,
    pub target_id: u64,
    pub old: Arc<Target>,
    pub new: Arc<Target>,
}

struct MutationLog {
    entries: Mutex<VecDeque<TargetPatch>>,
    seq: AtomicU64,
    capacity: usize,
}

impl MutationLog {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: Mutex::new(VecDeque::with_capacity(cap.min(1024))),
            seq: AtomicU64::new(0),
            capacity: cap,
        }
    }

    fn push(&self, target_id: u64, old: Arc<Target>, new: Arc<Target>) -> u64 {
        let mut g = self.entries.lock();
        let next = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
        if g.len() >= self.capacity {
            g.pop_front();
        }
        g.push_back(TargetPatch {
            seq: next,
            target_id,
            old,
            new,
        });
        next
    }

    fn latest_seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// 返回 `(after_seq..=latest]` 范围内的全部 patch；若断档则返回 `None` 表示需全量重建。
    fn collect_since(&self, after_seq: u64) -> Option<(u64, Vec<TargetPatch>)> {
        let g = self.entries.lock();
        let latest = self.seq.load(Ordering::Acquire);
        if after_seq >= latest {
            return Some((latest, Vec::new()));
        }
        let front = g.front()?;
        if front.seq > after_seq + 1 {
            return None;
        }
        let patches = g
            .iter()
            .filter(|p| p.seq > after_seq)
            .cloned()
            .collect();
        Some((latest, patches))
    }

    fn reset(&self) {
        self.entries.lock().clear();
    }
}

pub struct ShardSlot {
    pub shard_id: usize,
    pub buffer: DoubleBuffer<ShardIndex>,
    mutations: MutationLog,
    structural_dirty: AtomicBool,
    build_epoch: AtomicU64,
}

/// 聚合统计快照（用于 `GetIndexStats`）。
#[derive(Debug, Default)]
pub struct AggregatedStats {
    pub index_version: u64,
    pub build_ts_ms: i64,
    pub build_cost_ms: u64,
    pub forward_version: u64,
    pub valid_creative_count: u64,
    pub dims_restricted: [u64; crate::target_fields::NUM_DIMS],
    pub dims_inc_vals: [u64; crate::target_fields::NUM_DIMS],
    pub dims_exc_vals: [u64; crate::target_fields::NUM_DIMS],
    pub first_shard_dims: Vec<(String, String, String)>,
}

/// 分片倒排索引管理器：
/// - 每片独立 `DoubleBuffer<ShardIndex>`，2h 全量热切换逐片滚动，峰值额外内存仅 `1 / num_shards`。
/// - 第 1 层更新：状态/余额/预算耗尽通过 `AtomicU8` 就地秒级失效，不触碰倒排。
/// - 第 2 层更新：`Target` 变更写入分片 `MutationLog`，由 `sync_dirty_shards` 走 `patch_or_rebuild` 原地 patch。
/// - 第 3 层更新：`rolling_full_reload` 逐片重建并原子更新 `router`。
pub struct ShardedIndex {
    shards: Vec<Arc<ShardSlot>>,
    router: ArcSwap<FxHashMap<u64, u16>>,
    num_shards: usize,
    dims: Arc<DimRegistry>,
    version: AtomicU64,
}

impl ShardedIndex {
    pub fn build_all(
        fwd: &ForwardIndex,
        dims: Arc<DimRegistry>,
        num_shards: usize,
        reclaim_wait: Duration,
        mutation_log_cap: usize,
        pool: &rayon::ThreadPool,
        now_ms: i64,
    ) -> Self {
        let n = num_shards.max(1);
        let built: Vec<ShardIndex> = pool.install(|| {
            (0..n)
                .into_par_iter()
                .map(|sid| {
                    let snap = fwd.snapshot_shard(sid, n);
                    let mut idx = ShardIndex::default();
                    build_shard_into(&mut idx, sid, &snap, &dims, now_ms, 1, 1, 0);
                    idx
                })
                .collect()
        });

        let mut router = FxHashMap::default();
        let mut shards = Vec::with_capacity(n);
        for (sid, idx) in built.into_iter().enumerate() {
            for &cid in idx.creative_id_to_doc.keys() {
                router.insert(cid, sid as u16);
            }
            shards.push(Arc::new(ShardSlot {
                shard_id: sid,
                buffer: DoubleBuffer::new(idx, reclaim_wait),
                mutations: MutationLog::new(mutation_log_cap),
                structural_dirty: AtomicBool::new(false),
                build_epoch: AtomicU64::new(1),
            }));
        }

        Self {
            shards,
            router: ArcSwap::from_pointee(router),
            num_shards: n,
            dims,
            version: AtomicU64::new(1),
        }
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.num_shards
    }

    #[inline]
    pub fn index_version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    #[inline]
    pub fn shard_for_creative(&self, cid: u64) -> Option<usize> {
        self.router.load().get(&cid).map(|&s| s as usize)
    }

    #[inline]
    pub fn load_shard(&self, shard_id: usize) -> Arc<ShardIndex> {
        self.shards[shard_id].buffer.load()
    }

    #[inline]
    pub fn load_router(&self) -> Arc<FxHashMap<u64, u16>> {
        self.router.load_full()
    }

    /// 应用单条增量消息到正排，并按三层更新策略同步到分片索引：
    /// - 停投/余额不足/预算耗尽/审核未通过：直接 O(1) 写入活跃分片 `AtomicU8`；
    /// - 已有 `Target` 修改：写入相关分片 `MutationLog` 走亚毫秒原地 patch；
    /// - 新增/恢复/结构关系变更：标记对应分片 `structural_dirty`。
    pub fn apply_update_and_notify(
        &self,
        fwd: &ForwardIndex,
        msg: UpdateMessage,
    ) -> Result<ApplyResult> {
        let op = OpType::try_from(msg.op).unwrap_or(OpType::OpUnknown);
        let table = TableType::try_from(msg.table).unwrap_or(TableType::TableUnknown);

        // 变更前记录旧对象（用于 Target diff 与状态转移判断）
        let old_target = if op == OpType::OpUpsert && table == TableType::TableTarget {
            let tid = match msg.record.as_ref() {
                Some(Record::Target(t)) => t.target_id,
                _ => msg.id,
            };
            fwd.get_target(tid)
        } else {
            None
        };
        let old_unit = if op == OpType::OpUpsert && table == TableType::TableUnit {
            let uid = match msg.record.as_ref() {
                Some(Record::Unit(u)) => u.unit_id,
                _ => msg.id,
            };
            fwd.get_unit(uid)
        } else {
            None
        };
        let old_creative = if op == OpType::OpUpsert && table == TableType::TableCreative {
            let cid = match msg.record.as_ref() {
                Some(Record::Creative(c)) => c.creative_id,
                _ => msg.id,
            };
            fwd.get_creative(cid)
        } else {
            None
        };

        let enabled = Status::Enabled as i32;
        let approved = AuditStatus::AuditApproved as i32;
        let res = apply_update(fwd, msg.clone())?;
        if res != ApplyResult::Applied {
            return Ok(res);
        }

        match (op, table) {
            (OpType::OpUpsert, TableType::TableAccount) => {
                if let Some(Record::Account(a)) = msg.record {
                    let kill = if a.status != enabled {
                        Some(InvalidReason::StatusAccount)
                    } else if a.balance <= 0 {
                        Some(InvalidReason::AccountNoBalance)
                    } else {
                        None
                    };
                    if let Some(reason) = kill {
                        self.kill_account(a.account_id, reason);
                    } else {
                        self.mark_account_dirty(a.account_id);
                    }
                }
            }
            (OpType::OpUpsert, TableType::TableCampaign) => {
                if let Some(Record::Campaign(c)) = msg.record {
                    let kill = if c.status != enabled {
                        Some(InvalidReason::StatusCampaign)
                    } else if c.daily_budget > 0 && c.today_cost >= c.daily_budget {
                        Some(InvalidReason::CampaignBudgetExhausted)
                    } else {
                        None
                    };
                    if let Some(reason) = kill {
                        self.kill_campaign(c.campaign_id, reason);
                    } else {
                        self.mark_campaign_dirty(c.campaign_id);
                    }
                }
            }
            (OpType::OpUpsert, TableType::TableUnit) => {
                if let Some(Record::Unit(u)) = msg.record {
                    let sid = shard_of(u.unit_id, self.num_shards);
                    let kill = if u.status != enabled {
                        Some(InvalidReason::StatusUnit)
                    } else if u.daily_budget > 0 && u.today_cost >= u.daily_budget {
                        Some(InvalidReason::UnitBudgetExhausted)
                    } else {
                        None
                    };
                    let same_struct = old_unit
                        .as_ref()
                        .map(|o| o.campaign_id == u.campaign_id && o.target_id == u.target_id)
                        .unwrap_or(false);
                    if let (true, Some(reason)) = (same_struct, kill) {
                        let cur = self.shards[sid].buffer.load();
                        if let Some(&udoc) = cur.unit_id_to_doc.get(&u.unit_id) {
                            cur.live_unit_invalid[udoc as usize]
                                .store(reason as u8, Ordering::Release);
                            return Ok(res);
                        }
                    }
                    self.shards[sid]
                        .structural_dirty
                        .store(true, Ordering::Release);
                }
            }
            (OpType::OpUpsert, TableType::TableCreative) => {
                if let Some(Record::Creative(c)) = msg.record {
                    let sid = shard_of(c.unit_id, self.num_shards);
                    let kill = if c.status != enabled {
                        Some(InvalidReason::StatusCreative)
                    } else if c.audit_status != approved {
                        Some(InvalidReason::CreativeNotApproved)
                    } else {
                        None
                    };
                    let same_unit = old_creative
                        .as_ref()
                        .map(|o| o.unit_id == c.unit_id)
                        .unwrap_or(false);
                    if let (true, Some(reason)) = (same_unit, kill) {
                        let cur = self.shards[sid].buffer.load();
                        if let Some(&cdoc) = cur.creative_id_to_doc.get(&c.creative_id) {
                            cur.live_creative_invalid[cdoc as usize]
                                .store(reason as u8, Ordering::Release);
                            return Ok(res);
                        }
                    }
                    self.shards[sid]
                        .structural_dirty
                        .store(true, Ordering::Release);
                }
            }
            (OpType::OpUpsert, TableType::TableTarget) => {
                if let Some(Record::Target(t)) = msg.record {
                    let tid = t.target_id;
                    let new_arc = Arc::new(t);
                    if let Some(old_arc) = old_target {
                        for slot in &self.shards {
                            let cur = slot.buffer.load();
                            if cur.target_to_units.contains_key(&tid) {
                                slot.mutations
                                    .push(tid, Arc::clone(&old_arc), Arc::clone(&new_arc));
                            }
                        }
                    } else {
                        // 新增 Target 可能修复此前 TARGET_MISSING 的单元
                        for slot in &self.shards {
                            slot.structural_dirty.store(true, Ordering::Release);
                        }
                    }
                }
            }
            (OpType::OpDelete, TableType::TableCreative) => {
                if let Some(sid) = self.shard_for_creative(msg.id) {
                    let cur = self.shards[sid].buffer.load();
                    if let Some(&cdoc) = cur.creative_id_to_doc.get(&msg.id) {
                        cur.live_creative_invalid[cdoc as usize]
                            .store(InvalidReason::Orphan as u8, Ordering::Release);
                    }
                    self.shards[sid]
                        .structural_dirty
                        .store(true, Ordering::Release);
                }
            }
            (OpType::OpDelete, TableType::TableUnit) => {
                let sid = shard_of(msg.id, self.num_shards);
                let cur = self.shards[sid].buffer.load();
                if let Some(&udoc) = cur.unit_id_to_doc.get(&msg.id) {
                    cur.live_unit_invalid[udoc as usize]
                        .store(InvalidReason::Orphan as u8, Ordering::Release);
                }
                self.shards[sid]
                    .structural_dirty
                    .store(true, Ordering::Release);
            }
            (OpType::OpDelete, TableType::TableAccount) => {
                self.kill_account(msg.id, InvalidReason::Orphan);
                self.mark_account_dirty(msg.id);
            }
            (OpType::OpDelete, TableType::TableCampaign) => {
                self.kill_campaign(msg.id, InvalidReason::Orphan);
                self.mark_campaign_dirty(msg.id);
            }
            (OpType::OpDelete, TableType::TableTarget) => {
                for slot in &self.shards {
                    let cur = slot.buffer.load();
                    if let Some(udocs) = cur.target_to_units.get(&msg.id) {
                        for &udoc in udocs.iter() {
                            cur.live_unit_invalid[udoc as usize]
                                .store(InvalidReason::TargetMissing as u8, Ordering::Release);
                        }
                        slot.structural_dirty.store(true, Ordering::Release);
                    }
                }
            }
            _ => {}
        }

        Ok(res)
    }

    fn kill_account(&self, account_id: u64, reason: InvalidReason) {
        for slot in &self.shards {
            let cur = slot.buffer.load();
            if let Some(udocs) = cur.account_to_units.get(&account_id) {
                for &udoc in udocs.iter() {
                    cur.live_unit_invalid[udoc as usize].store(reason as u8, Ordering::Release);
                }
            }
        }
    }

    fn mark_account_dirty(&self, account_id: u64) {
        let mut hit = false;
        for slot in &self.shards {
            let cur = slot.buffer.load();
            if cur.account_to_units.contains_key(&account_id) {
                slot.structural_dirty.store(true, Ordering::Release);
                hit = true;
            }
        }
        if !hit {
            for slot in &self.shards {
                slot.structural_dirty.store(true, Ordering::Release);
            }
        }
    }

    fn kill_campaign(&self, campaign_id: u64, reason: InvalidReason) {
        for slot in &self.shards {
            let cur = slot.buffer.load();
            if let Some(udocs) = cur.campaign_to_units.get(&campaign_id) {
                for &udoc in udocs.iter() {
                    cur.live_unit_invalid[udoc as usize].store(reason as u8, Ordering::Release);
                }
            }
        }
    }

    fn mark_campaign_dirty(&self, campaign_id: u64) {
        let mut hit = false;
        for slot in &self.shards {
            let cur = slot.buffer.load();
            if cur.campaign_to_units.contains_key(&campaign_id) {
                slot.structural_dirty.store(true, Ordering::Release);
                hit = true;
            }
        }
        if !hit {
            for slot in &self.shards {
                slot.structural_dirty.store(true, Ordering::Release);
            }
        }
    }

    /// 增量同步所有有变更的分片：优先走 `DoubleBuffer::patch_or_rebuild` 原地 patch，
    /// 结构变更/排期到期/备槽断档时自动回退为单分片重建。
    pub fn sync_dirty_shards(&self, fwd: &ForwardIndex, now_ms: i64) -> Result<(u64, u64)> {
        let mut patched = 0u64;
        let mut rebuilt = 0u64;
        let mut router_dirty = false;

        for slot in &self.shards {
            let cur = slot.buffer.load();
            let latest_seq = slot.mutations.latest_seq();
            let dirty = slot.structural_dirty.load(Ordering::Acquire);
            let time_due = now_ms >= cur.next_time_boundary_ms;

            if dirty || time_due {
                slot.structural_dirty.store(false, Ordering::Release);
                let ver = self.version.fetch_add(1, Ordering::AcqRel) + 1;
                let epoch = slot.build_epoch.fetch_add(1, Ordering::AcqRel) + 1;
                let snap = fwd.snapshot_shard(slot.shard_id, self.num_shards);
                let seq = slot.mutations.latest_seq();
                let dims = Arc::clone(&self.dims);
                slot.buffer.update(|b| {
                    build_shard_into(b, slot.shard_id, &snap, &dims, now_ms, ver, epoch, seq);
                    Ok(())
                })?;
                rebuilt += 1;
                router_dirty = true;
                continue;
            }

            if latest_seq > cur.applied_mutation_seq {
                let ver = self.version.fetch_add(1, Ordering::AcqRel) + 1;
                let cur_epoch = slot.build_epoch.load(Ordering::Acquire);
                let dims = Arc::clone(&self.dims);
                let (_, was_patched) = slot.buffer.patch_or_rebuild(
                    |standby| {
                        if standby.version == 0 || standby.build_epoch != cur_epoch {
                            return Ok(false);
                        }
                        let Some((new_seq, patches)) =
                            slot.mutations.collect_since(standby.applied_mutation_seq)
                        else {
                            return Ok(false);
                        };
                        for p in &patches {
                            patch_target(standby, p.target_id, &p.old, &p.new);
                        }
                        standby.applied_mutation_seq = new_seq;
                        standby.version = ver;
                        standby.build_ts_ms = now_ms;
                        Ok(true)
                    },
                    |b| {
                        // 与当前 active 共享同一 cur_epoch（仅在结构变更/全量热切换时才递增 epoch），
                        // 这样后续 Target 变更即可稳定走原地增量 patch 路径。
                        let snap = fwd.snapshot_shard(slot.shard_id, self.num_shards);
                        let seq = slot.mutations.latest_seq();
                        build_shard_into(b, slot.shard_id, &snap, &dims, now_ms, ver, cur_epoch, seq);
                        Ok(())
                    },
                )?;
                if was_patched {
                    patched += 1;
                } else {
                    rebuilt += 1;
                    router_dirty = true;
                }
            }
        }

        if router_dirty {
            self.rebuild_router();
        }
        Ok((patched, rebuilt))
    }

    /// 2 小时全量热切换：逐片滚动重建，每次只额外占用 `1 / num_shards` 内存，切换后原子刷新路由表。
    pub fn rolling_full_reload(&self, new_fwd: &ForwardIndex, now_ms: i64) -> Result<u64> {
        let mut rebuilt = 0u64;
        for slot in &self.shards {
            slot.structural_dirty.store(false, Ordering::Release);
            slot.mutations.reset();
            let ver = self.version.fetch_add(1, Ordering::AcqRel) + 1;
            let epoch = slot.build_epoch.fetch_add(1, Ordering::AcqRel) + 1;
            let seq = slot.mutations.latest_seq();
            let snap = new_fwd.snapshot_shard(slot.shard_id, self.num_shards);
            let dims = Arc::clone(&self.dims);
            slot.buffer.update(|b| {
                build_shard_into(b, slot.shard_id, &snap, &dims, now_ms, ver, epoch, seq);
                Ok(())
            })?;
            rebuilt += 1;
        }
        self.rebuild_router();
        Ok(rebuilt)
    }

    fn rebuild_router(&self) {
        let mut router = FxHashMap::default();
        for slot in &self.shards {
            let cur = slot.buffer.load();
            for &cid in cur.creative_id_to_doc.keys() {
                router.insert(cid, slot.shard_id as u16);
            }
        }
        self.router.store(Arc::new(router));
    }

    pub fn aggregate_stats(&self) -> AggregatedStats {
        let mut agg = AggregatedStats {
            index_version: self.index_version(),
            ..Default::default()
        };
        for (i, slot) in self.shards.iter().enumerate() {
            let cur = slot.buffer.load();
            if cur.build_ts_ms > agg.build_ts_ms {
                agg.build_ts_ms = cur.build_ts_ms;
            }
            agg.build_cost_ms += cur.build_cost_ms;
            if cur.forward_version > agg.forward_version {
                agg.forward_version = cur.forward_version;
            }
            agg.valid_creative_count += cur.valid_creative_count;
            for d in &cur.dims {
                agg.dims_restricted[d.dim_id] += d.restricted.len();
                agg.dims_inc_vals[d.dim_id] =
                    agg.dims_inc_vals[d.dim_id].max(d.include_value_count());
                agg.dims_exc_vals[d.dim_id] =
                    agg.dims_exc_vals[d.dim_id].max(d.exclude_value_count());
            }
            if i == 0 {
                agg.first_shard_dims = cur
                    .dims
                    .iter()
                    .map(|d| {
                        (
                            d.name.to_string(),
                            d.source.as_str().to_string(),
                            d.missing.as_str().to_string(),
                        )
                    })
                    .collect();
            }
        }
        agg
    }
}
