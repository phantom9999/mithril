use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use roaring::RoaringBitmap;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::config::{DimRegistry, DimSource, MissingPolicy};
use crate::double_buffer::Reusable;
use crate::forward::ForwardSnapshot;
use crate::pb::model::{AuditStatus, Status, Target};
use crate::target_fields::{dim_meta, target_dims, DIM_METAS, NUM_DIMS};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InvalidReason {
    #[default]
    Valid = 0,
    Orphan = 1,
    StatusAccount = 2,
    AccountNoBalance = 3,
    StatusCampaign = 4,
    OutOfSchedule = 5,
    CampaignBudgetExhausted = 6,
    StatusUnit = 7,
    UnitBudgetExhausted = 8,
    TargetMissing = 9,
    StatusCreative = 10,
    CreativeNotApproved = 11,
}

impl InvalidReason {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => InvalidReason::Valid,
            1 => InvalidReason::Orphan,
            2 => InvalidReason::StatusAccount,
            3 => InvalidReason::AccountNoBalance,
            4 => InvalidReason::StatusCampaign,
            5 => InvalidReason::OutOfSchedule,
            6 => InvalidReason::CampaignBudgetExhausted,
            7 => InvalidReason::StatusUnit,
            8 => InvalidReason::UnitBudgetExhausted,
            9 => InvalidReason::TargetMissing,
            10 => InvalidReason::StatusCreative,
            11 => InvalidReason::CreativeNotApproved,
            _ => InvalidReason::Orphan,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            InvalidReason::Valid => "VALID",
            InvalidReason::Orphan => "ORPHAN",
            InvalidReason::StatusAccount => "STATUS_ACCOUNT",
            InvalidReason::AccountNoBalance => "ACCOUNT_NO_BALANCE",
            InvalidReason::StatusCampaign => "STATUS_CAMPAIGN",
            InvalidReason::OutOfSchedule => "OUT_OF_SCHEDULE",
            InvalidReason::CampaignBudgetExhausted => "CAMPAIGN_BUDGET_EXHAUSTED",
            InvalidReason::StatusUnit => "STATUS_UNIT",
            InvalidReason::UnitBudgetExhausted => "UNIT_BUDGET_EXHAUSTED",
            InvalidReason::TargetMissing => "TARGET_MISSING",
            InvalidReason::StatusCreative => "STATUS_CREATIVE",
            InvalidReason::CreativeNotApproved => "CREATIVE_NOT_APPROVED",
        }
    }
}

/// 扁平 SOA 单元正排元信息（供业务过滤 DAG O(1) 下标直读，避免多层 HashMap 跳转）。
#[derive(Debug, Clone, Copy)]
pub struct UnitMeta {
    pub unit_id: u64,
    pub campaign_id: u64,
    pub account_id: u64,
    pub target_id: u64,
    pub industry_id: u32,
    pub promotion_type: u32,
    pub bid_type: u32,
    pub bid: i64,
    pub invalid: InvalidReason,
}

/// 扁平 SOA 创意正排元信息。
#[derive(Debug, Clone, Copy)]
pub struct CreativeMeta {
    pub creative_id: u64,
    /// `u32::MAX` 表示所属单元缺失（ORPHAN）
    pub unit_doc: u32,
    pub creative_type: u32,
    pub width: u32,
    pub height: u32,
    pub invalid: InvalidReason,
}

/// include 倒排存储：小值域采用密集 `Vec` 数组（可选预并入 `no_include`），高基数维度使用 `FxHashMap`。
#[derive(Debug)]
pub enum IncludeStore {
    Dense {
        dense_max: u64,
        raw: Vec<RoaringBitmap>,
        /// 仅当 `premerged == true` 时填充：`effective[v] = raw[v] | no_include`
        effective: Vec<RoaringBitmap>,
        overflow: FxHashMap<u64, RoaringBitmap>,
        premerged: bool,
    },
    Sparse(FxHashMap<u64, RoaringBitmap>),
}

impl IncludeStore {
    pub fn new(dense_max: Option<u64>, premerge: bool) -> Self {
        match dense_max {
            Some(max) => {
                let len = (max as usize) + 1;
                IncludeStore::Dense {
                    dense_max: max,
                    raw: (0..len).map(|_| RoaringBitmap::new()).collect(),
                    effective: if premerge {
                        (0..len).map(|_| RoaringBitmap::new()).collect()
                    } else {
                        Vec::new()
                    },
                    overflow: FxHashMap::default(),
                    premerged: premerge,
                }
            }
            None => IncludeStore::Sparse(FxHashMap::default()),
        }
    }

    pub fn insert(&mut self, value: u64, doc: u32) {
        match self {
            IncludeStore::Dense {
                dense_max,
                raw,
                overflow,
                ..
            } => {
                if value <= *dense_max {
                    raw[value as usize].insert(doc);
                } else {
                    overflow.entry(value).or_default().insert(doc);
                }
            }
            IncludeStore::Sparse(map) => {
                map.entry(value).or_default().insert(doc);
            }
        }
    }

    pub fn remove(&mut self, value: u64, doc: u32) {
        match self {
            IncludeStore::Dense {
                dense_max,
                raw,
                overflow,
                ..
            } => {
                if value <= *dense_max {
                    raw[value as usize].remove(doc);
                } else if let Some(bm) = overflow.get_mut(&value) {
                    bm.remove(doc);
                }
            }
            IncludeStore::Sparse(map) => {
                if let Some(bm) = map.get_mut(&value) {
                    bm.remove(doc);
                }
            }
        }
    }

    #[inline]
    pub fn get_raw(&self, value: u64) -> Option<&RoaringBitmap> {
        match self {
            IncludeStore::Dense {
                dense_max,
                raw,
                overflow,
                ..
            } => {
                if value <= *dense_max {
                    let bm = &raw[value as usize];
                    if bm.is_empty() {
                        None
                    } else {
                        Some(bm)
                    }
                } else {
                    overflow.get(&value).filter(|bm| !bm.is_empty())
                }
            }
            IncludeStore::Sparse(map) => map.get(&value).filter(|bm| !bm.is_empty()),
        }
    }

    /// 当该维度开启 `premerge_no_include` 且 `value <= dense_max` 时返回预并入 `no_include` 的 posting。
    #[inline]
    pub fn get_effective(&self, value: u64) -> Option<&RoaringBitmap> {
        match self {
            IncludeStore::Dense {
                dense_max,
                effective,
                premerged: true,
                ..
            } if value <= *dense_max => Some(&effective[value as usize]),
            _ => None,
        }
    }

    #[inline]
    pub fn is_premerged(&self) -> bool {
        matches!(
            self,
            IncludeStore::Dense {
                premerged: true,
                ..
            }
        )
    }

    pub fn rebuild_effective(&mut self, no_include: &RoaringBitmap) {
        if let IncludeStore::Dense {
            raw,
            effective,
            premerged: true,
            ..
        } = self
        {
            for (eff, r) in effective.iter_mut().zip(raw.iter()) {
                eff.clone_from(no_include);
                *eff |= r;
            }
        }
    }

    pub fn value_count(&self) -> u64 {
        match self {
            IncludeStore::Dense { raw, overflow, .. } => {
                raw.iter().filter(|b| !b.is_empty()).count() as u64
                    + overflow.values().filter(|b| !b.is_empty()).count() as u64
            }
            IncludeStore::Sparse(map) => map.values().filter(|b| !b.is_empty()).count() as u64,
        }
    }

    pub fn optimize(&mut self) {
        // roaring-rs 0.10 仅内置 Array/Bitmap 两种容器（无 Run Container run_optimize），
        // 插入超过阈值（4096）自动切换为紧凑 Bitmap 容器；如需 RLE 压缩可换用 croaring。
    }

    pub fn clear(&mut self) {
        match self {
            IncludeStore::Dense {
                raw,
                effective,
                overflow,
                ..
            } => {
                for bm in raw.iter_mut() {
                    bm.clear();
                }
                for bm in effective.iter_mut() {
                    bm.clear();
                }
                overflow.clear();
            }
            IncludeStore::Sparse(map) => map.clear(),
        }
    }
}

/// 单个定向维度的单元粒度倒排索引。
#[derive(Debug)]
pub struct DimIndex {
    pub dim_id: usize,
    pub name: &'static str,
    pub source: DimSource,
    pub missing: MissingPolicy,
    pub include: IncludeStore,
    pub exclude: FxHashMap<u64, RoaringBitmap>,
    /// 在该维度存在 include 限制的有效 unit_doc 集合
    pub restricted: RoaringBitmap,
    /// valid_units - restricted
    pub no_include: RoaringBitmap,
}

impl DimIndex {
    pub fn new(dim_id: usize, source: DimSource, missing: MissingPolicy) -> Self {
        let meta = dim_meta(dim_id);
        Self {
            dim_id,
            name: meta.name,
            source,
            missing,
            include: IncludeStore::new(meta.dense_max, meta.premerge_no_include),
            exclude: FxHashMap::default(),
            restricted: RoaringBitmap::new(),
            no_include: RoaringBitmap::new(),
        }
    }

    pub fn include_value_count(&self) -> u64 {
        self.include.value_count()
    }

    pub fn exclude_value_count(&self) -> u64 {
        self.exclude.values().filter(|b| !b.is_empty()).count() as u64
    }

    pub fn optimize(&mut self) {
        self.include.optimize();
    }

    pub fn clear(&mut self) {
        self.include.clear();
        self.exclude.clear();
        self.restricted.clear();
        self.no_include.clear();
    }

    /// 增量更新单个 `unit_doc` 在当前维度上的定向规则（仅操作变更的 posting list）。
    pub fn patch_unit(
        &mut self,
        unit_doc: u32,
        old_inc: &[u64],
        new_inc: &[u64],
        old_exc: &[u64],
        new_exc: &[u64],
    ) {
        if old_inc != new_inc {
            for &v in old_inc {
                self.include.remove(v, unit_doc);
            }
            for &v in new_inc {
                self.include.insert(v, unit_doc);
            }
            let was_restricted = !old_inc.is_empty();
            let now_restricted = !new_inc.is_empty();
            let no_inc_changed = was_restricted != now_restricted;
            if now_restricted {
                self.restricted.insert(unit_doc);
                self.no_include.remove(unit_doc);
            } else {
                self.restricted.remove(unit_doc);
                self.no_include.insert(unit_doc);
            }
            // 维护预并入的 effective 位图
            if let IncludeStore::Dense {
                dense_max,
                raw,
                effective,
                premerged: true,
                ..
            } = &mut self.include
            {
                if no_inc_changed {
                    // no_include 状态翻转会影响该维度所有 effective 槽位（仅 2..=30 个小位图）
                    for (eff, r) in effective.iter_mut().zip(raw.iter()) {
                        eff.clone_from(&self.no_include);
                        *eff |= r;
                    }
                } else {
                    for &v in old_inc.iter().chain(new_inc.iter()) {
                        if v <= *dense_max {
                            let i = v as usize;
                            effective[i].clone_from(&self.no_include);
                            effective[i] |= &raw[i];
                        }
                    }
                }
            }
        }
        if old_exc != new_exc {
            for &v in old_exc {
                if let Some(bm) = self.exclude.get_mut(&v) {
                    bm.remove(unit_doc);
                }
            }
            for &v in new_exc {
                self.exclude.entry(v).or_default().insert(unit_doc);
            }
        }
    }
}

/// 单个逻辑分片上的单元粒度倒排 + 扁平 SOA 正排（双 buffer 切换的负载对象）。
#[derive(Debug)]
pub struct ShardIndex {
    pub shard_id: usize,
    pub version: u64,
    /// 每次全量构建/2h 热切换递增，避免增量 patch 跨 epoch 错误套用
    pub build_epoch: u64,
    pub build_ts_ms: i64,
    pub build_cost_ms: u64,
    pub forward_version: u64,
    pub applied_mutation_seq: u64,

    // 单元表（按 (account_id, campaign_id, unit_id) 聚簇分配 doc_id）
    pub units: Vec<UnitMeta>,
    pub unit_id_to_doc: FxHashMap<u64, u32>,
    /// 第 1 层 O(1) 快变失效开关：启停/余额/预算耗尽就地写入，无需重建倒排
    pub live_unit_invalid: Vec<AtomicU8>,
    pub valid_units: RoaringBitmap,
    pub target_to_units: FxHashMap<u64, SmallVec<[u32; 4]>>,
    pub account_to_units: FxHashMap<u64, SmallVec<[u32; 8]>>,
    pub campaign_to_units: FxHashMap<u64, SmallVec<[u32; 8]>>,

    // 创意表（按 (unit_doc, creative_id) 聚簇分配 doc_id）
    pub creatives: Vec<CreativeMeta>,
    pub creative_id_to_doc: FxHashMap<u64, u32>,
    pub live_creative_invalid: Vec<AtomicU8>,
    pub valid_creative_count: u64,

    // 单元粒度倒排（固定长度 NUM_DIMS，按 dim_order 过滤率降序遍历）
    pub dims: Vec<DimIndex>,
    pub dim_order: [usize; NUM_DIMS],

    pub next_time_boundary_ms: i64,
    pub account_count: u64,
    pub campaign_count: u64,
    pub unit_count: u64,
    pub target_count: u64,
}

impl Default for ShardIndex {
    fn default() -> Self {
        Self {
            shard_id: 0,
            version: 0,
            build_epoch: 0,
            build_ts_ms: 0,
            build_cost_ms: 0,
            forward_version: 0,
            applied_mutation_seq: 0,
            units: Vec::new(),
            unit_id_to_doc: FxHashMap::default(),
            live_unit_invalid: Vec::new(),
            valid_units: RoaringBitmap::new(),
            target_to_units: FxHashMap::default(),
            account_to_units: FxHashMap::default(),
            campaign_to_units: FxHashMap::default(),
            creatives: Vec::new(),
            creative_id_to_doc: FxHashMap::default(),
            live_creative_invalid: Vec::new(),
            valid_creative_count: 0,
            dims: Vec::new(),
            dim_order: std::array::from_fn(|i| i),
            next_time_boundary_ms: i64::MAX,
            account_count: 0,
            campaign_count: 0,
            unit_count: 0,
            target_count: 0,
        }
    }
}

impl Reusable for ShardIndex {
    fn reset(&mut self) {
        self.version = 0;
        self.build_epoch = 0;
        self.build_ts_ms = 0;
        self.build_cost_ms = 0;
        self.forward_version = 0;
        self.applied_mutation_seq = 0;
        self.units.clear();
        self.unit_id_to_doc.clear();
        self.live_unit_invalid.clear();
        self.valid_units.clear();
        self.target_to_units.clear();
        self.account_to_units.clear();
        self.campaign_to_units.clear();
        self.creatives.clear();
        self.creative_id_to_doc.clear();
        self.live_creative_invalid.clear();
        self.valid_creative_count = 0;
        for d in &mut self.dims {
            d.clear();
        }
        self.next_time_boundary_ms = i64::MAX;
        self.account_count = 0;
        self.campaign_count = 0;
        self.unit_count = 0;
        self.target_count = 0;
    }
}

impl ShardIndex {
    #[inline]
    pub fn unit_live_reason(&self, unit_doc: u32) -> InvalidReason {
        InvalidReason::from_u8(self.live_unit_invalid[unit_doc as usize].load(Ordering::Acquire))
    }

    #[inline]
    pub fn creative_live_reason(&self, creative_doc: u32) -> InvalidReason {
        InvalidReason::from_u8(
            self.live_creative_invalid[creative_doc as usize].load(Ordering::Acquire),
        )
    }

    pub fn recompute_dim_order(&mut self) {
        let mut order: [usize; NUM_DIMS] = std::array::from_fn(|i| i);
        order.sort_by(|&a, &b| {
            self.dims[b]
                .restricted
                .len()
                .cmp(&self.dims[a].restricted.len())
                .then_with(|| self.dims[a].name.cmp(self.dims[b].name))
        });
        self.dim_order = order;
    }
}

pub fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// 从单分片正排快照构建单元粒度倒排索引并写入 `idx`。
#[allow(clippy::too_many_arguments)]
pub fn build_shard_into(
    idx: &mut ShardIndex,
    shard_id: usize,
    snap: &ForwardSnapshot,
    dims_cfg: &DimRegistry,
    now_ms: i64,
    version: u64,
    build_epoch: u64,
    mutation_seq: u64,
) {
    let start = Instant::now();
    idx.shard_id = shard_id;

    // 预计算下次排期时间边界
    let mut next_boundary = i64::MAX;
    for camp in snap.campaigns.values() {
        if camp.begin_time > now_ms && camp.begin_time < next_boundary {
            next_boundary = camp.begin_time;
        }
        if camp.end_time > now_ms && camp.end_time < next_boundary {
            next_boundary = camp.end_time;
        }
    }

    // 初始化或复用 NUM_DIMS 个维度槽位
    if idx.dims.len() != NUM_DIMS {
        idx.dims = DIM_METAS
            .iter()
            .map(|m| {
                let cfg = dims_cfg.get_or_default(m.name);
                DimIndex::new(m.id, cfg.source, cfg.missing)
            })
            .collect();
    } else {
        for m in &DIM_METAS {
            let cfg = dims_cfg.get_or_default(m.name);
            idx.dims[m.id].source = cfg.source;
            idx.dims[m.id].missing = cfg.missing;
            idx.dims[m.id].clear();
        }
    }

    // 按 (account_id, campaign_id, unit_id) 聚簇排序，提升容器局部性与缓存命中率
    let mut unit_keys: Vec<(u64, u64, u64)> = snap
        .units
        .values()
        .map(|u| {
            let acc_id = snap
                .campaigns
                .get(&u.campaign_id)
                .map(|c| c.account_id)
                .unwrap_or(u64::MAX);
            (acc_id, u.campaign_id, u.unit_id)
        })
        .collect();
    unit_keys.sort_unstable();

    idx.units.reserve(unit_keys.len());
    idx.unit_id_to_doc.reserve(unit_keys.len());
    idx.live_unit_invalid.reserve(unit_keys.len());

    let enabled = Status::Enabled as i32;
    let approved = AuditStatus::AuditApproved as i32;

    for (doc_idx, (_, _, uid)) in unit_keys.into_iter().enumerate() {
        let udoc = u32::try_from(doc_idx).expect("unit 数量超过 u32::MAX");
        let unit = &snap.units[&uid];
        let camp = snap.campaigns.get(&unit.campaign_id);
        let acc = camp.and_then(|c| snap.accounts.get(&c.account_id));

        let (account_id, industry_id, promotion_type, reason) = match (camp, acc) {
            (Some(c), Some(a)) => {
                let r = if a.status != enabled {
                    InvalidReason::StatusAccount
                } else if a.balance <= 0 {
                    InvalidReason::AccountNoBalance
                } else if c.status != enabled {
                    InvalidReason::StatusCampaign
                } else if (c.begin_time != 0 && now_ms < c.begin_time)
                    || (c.end_time != 0 && now_ms >= c.end_time)
                {
                    InvalidReason::OutOfSchedule
                } else if c.daily_budget > 0 && c.today_cost >= c.daily_budget {
                    InvalidReason::CampaignBudgetExhausted
                } else if unit.status != enabled {
                    InvalidReason::StatusUnit
                } else if unit.daily_budget > 0 && unit.today_cost >= unit.daily_budget {
                    InvalidReason::UnitBudgetExhausted
                } else if unit.target_id != 0 && !snap.targets.contains_key(&unit.target_id) {
                    InvalidReason::TargetMissing
                } else {
                    InvalidReason::Valid
                };
                (c.account_id, a.industry_id, c.promotion_type, r)
            }
            _ => (0, 0, 0, InvalidReason::Orphan),
        };

        idx.units.push(UnitMeta {
            unit_id: uid,
            campaign_id: unit.campaign_id,
            account_id,
            target_id: unit.target_id,
            industry_id,
            promotion_type,
            bid_type: unit.bid_type,
            bid: unit.bid,
            invalid: reason,
        });
        idx.unit_id_to_doc.insert(uid, udoc);
        idx.live_unit_invalid.push(AtomicU8::new(reason as u8));

        if camp.is_some() && acc.is_some() {
            idx.account_to_units
                .entry(account_id)
                .or_default()
                .push(udoc);
            idx.campaign_to_units
                .entry(unit.campaign_id)
                .or_default()
                .push(udoc);
        }

        if reason != InvalidReason::Valid {
            continue;
        }
        idx.valid_units.push(udoc);
        if unit.target_id != 0 {
            idx.target_to_units
                .entry(unit.target_id)
                .or_default()
                .push(udoc);
            let target = &snap.targets[&unit.target_id];
            for (dim_id, (_, inc, exc)) in target_dims(target).into_iter().enumerate() {
                if inc.is_empty() && exc.is_empty() {
                    continue;
                }
                let d = &mut idx.dims[dim_id];
                if !inc.is_empty() {
                    d.restricted.insert(udoc);
                    for &v in inc {
                        d.include.insert(v, udoc);
                    }
                }
                for &v in exc {
                    d.exclude.entry(v).or_default().insert(udoc);
                }
            }
        }
    }

    // 计算 no_include 并预并入 effective 密集槽位
    for d in &mut idx.dims {
        d.no_include = &idx.valid_units - &d.restricted;
        d.include.rebuild_effective(&d.no_include);
        d.optimize();
    }
    idx.recompute_dim_order();

    // 创意按 (unit_doc, creative_id) 聚簇排序
    let mut cr_keys: Vec<(u32, u64)> = snap
        .creatives
        .values()
        .map(|cr| {
            let udoc = idx
                .unit_id_to_doc
                .get(&cr.unit_id)
                .copied()
                .unwrap_or(u32::MAX);
            (udoc, cr.creative_id)
        })
        .collect();
    cr_keys.sort_unstable();

    idx.creatives.reserve(cr_keys.len());
    idx.creative_id_to_doc.reserve(cr_keys.len());
    idx.live_creative_invalid.reserve(cr_keys.len());

    let mut valid_cr = 0u64;
    for (doc_idx, (udoc, cid)) in cr_keys.into_iter().enumerate() {
        let cdoc = u32::try_from(doc_idx).expect("creative 数量超过 u32::MAX");
        let cr = &snap.creatives[&cid];
        let reason = if udoc == u32::MAX {
            InvalidReason::Orphan
        } else {
            let unit_reason = idx.units[udoc as usize].invalid;
            if unit_reason != InvalidReason::Valid {
                unit_reason
            } else if cr.status != enabled {
                InvalidReason::StatusCreative
            } else if cr.audit_status != approved {
                InvalidReason::CreativeNotApproved
            } else {
                InvalidReason::Valid
            }
        };
        if reason == InvalidReason::Valid {
            valid_cr += 1;
        }
        idx.creatives.push(CreativeMeta {
            creative_id: cid,
            unit_doc: udoc,
            creative_type: cr.creative_type,
            width: cr.width,
            height: cr.height,
            invalid: reason,
        });
        idx.creative_id_to_doc.insert(cid, cdoc);
        idx.live_creative_invalid.push(AtomicU8::new(reason as u8));
    }

    idx.valid_creative_count = valid_cr;
    idx.version = version;
    idx.build_epoch = build_epoch;
    idx.build_ts_ms = now_ms;
    idx.build_cost_ms = start.elapsed().as_millis() as u64;
    idx.forward_version = snap.version;
    idx.applied_mutation_seq = mutation_seq;
    idx.next_time_boundary_ms = next_boundary;
    idx.account_count = snap.total_counts.accounts;
    idx.campaign_count = snap.total_counts.campaigns;
    idx.unit_count = snap.total_counts.units;
    idx.target_count = snap.total_counts.targets;
}

/// 在备槽 `ShardIndex` 上原地增量 patch 单条 `Target` 变更，不触发全量重建。
pub fn patch_target(idx: &mut ShardIndex, target_id: u64, old: &Target, new: &Target) {
    let Some(unit_docs) = idx.target_to_units.get(&target_id) else {
        return;
    };
    let old_dims = target_dims(old);
    let new_dims = target_dims(new);
    let mut changed = false;
    for dim_id in 0..NUM_DIMS {
        let (_, old_inc, old_exc) = old_dims[dim_id];
        let (_, new_inc, new_exc) = new_dims[dim_id];
        if old_inc == new_inc && old_exc == new_exc {
            continue;
        }
        changed = true;
        let d = &mut idx.dims[dim_id];
        for &udoc in unit_docs.iter() {
            d.patch_unit(udoc, old_inc, new_inc, old_exc, new_exc);
        }
    }
    if changed {
        idx.recompute_dim_order();
    }
}
