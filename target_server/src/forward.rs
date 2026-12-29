use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use parking_lot::{Mutex, RwLock};

use crate::pb::model::{Account, Campaign, Creative, TableType, Target, Unit, UpdateMessage};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApplyResult {
    Applied,
    Stale,
    NotFound,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ForwardCounts {
    pub accounts: u64,
    pub campaigns: u64,
    pub units: u64,
    pub creatives: u64,
    pub targets: u64,
}

/// 根据 `unit_id` 计算所属逻辑分片 ID。
#[inline]
pub fn shard_of(unit_id: u64, num_shards: usize) -> usize {
    (unit_id as usize) % num_shards.max(1)
}

/// 四层广告正排与定向表的一份一致性快照（全量或单分片），供后台构建倒排使用。
/// 只克隆 `Arc`，不深拷贝 protobuf 实体，且在构建倒排时不持有正排锁。
#[derive(Debug, Clone, Default)]
pub struct ForwardSnapshot {
    pub accounts: HashMap<u64, Arc<Account>>,
    pub campaigns: HashMap<u64, Arc<Campaign>>,
    pub units: HashMap<u64, Arc<Unit>>,
    pub creatives: HashMap<u64, Arc<Creative>>,
    pub targets: HashMap<u64, Arc<Target>>,
    pub total_counts: ForwardCounts,
    pub version: u64,
}

/// 有界实时增量环形缓冲区：供 2 小时全量快照热切换时追平切换窗口内的增量。
pub struct DeltaRing {
    buf: Mutex<VecDeque<(u64, UpdateMessage)>>,
    seq: AtomicU64,
    capacity: usize,
}

impl DeltaRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            buf: Mutex::new(VecDeque::with_capacity(cap.min(4096))),
            seq: AtomicU64::new(0),
            capacity: cap,
        }
    }

    pub fn push(&self, msg: UpdateMessage) -> u64 {
        let mut guard = self.buf.lock();
        let next = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back((next, msg));
        next
    }

    pub fn current_seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// 返回所有 `seq > after_seq` 的消息；若缓冲发生淘汰断档则返回 `truncated = true`。
    pub fn since(&self, after_seq: u64) -> (Vec<UpdateMessage>, bool) {
        let guard = self.buf.lock();
        let cur = self.seq.load(Ordering::Acquire);
        if after_seq >= cur {
            return (Vec::new(), false);
        }
        let truncated = match guard.front() {
            Some((first_seq, _)) => *first_seq > after_seq + 1,
            None => cur > after_seq,
        };
        let msgs = guard
            .iter()
            .filter(|(s, _)| *s > after_seq)
            .map(|(_, m)| m.clone())
            .collect();
        (msgs, truncated)
    }
}

/// 四层正排与定向表内存存储，按 account -> campaign -> unit -> creative -> target 固定顺序加锁。
pub struct ForwardIndex {
    accounts: RwLock<HashMap<u64, Arc<Account>>>,
    campaigns: RwLock<HashMap<u64, Arc<Campaign>>>,
    units: RwLock<HashMap<u64, Arc<Unit>>>,
    creatives: RwLock<HashMap<u64, Arc<Creative>>>,
    targets: RwLock<HashMap<u64, Arc<Target>>>,
    version: AtomicU64,
}

impl Default for ForwardIndex {
    fn default() -> Self {
        Self::new()
    }
}

fn upsert_into<T>(
    map: &RwLock<HashMap<u64, Arc<T>>>,
    id: u64,
    new_version: i64,
    record: T,
    get_version: fn(&T) -> i64,
    bump: &AtomicU64,
) -> ApplyResult {
    let mut guard = map.write();
    if let Some(existing) = guard.get(&id) {
        if new_version < get_version(existing) {
            return ApplyResult::Stale;
        }
    }
    guard.insert(id, Arc::new(record));
    bump.fetch_add(1, Ordering::Release);
    ApplyResult::Applied
}

fn delete_from<T>(
    map: &RwLock<HashMap<u64, Arc<T>>>,
    id: u64,
    msg_version: i64,
    get_version: fn(&T) -> i64,
    bump: &AtomicU64,
) -> ApplyResult {
    let mut guard = map.write();
    let Some(existing) = guard.get(&id) else {
        return ApplyResult::NotFound;
    };
    if msg_version != 0 && get_version(existing) > msg_version {
        return ApplyResult::Stale;
    }
    guard.remove(&id);
    bump.fetch_add(1, Ordering::Release);
    ApplyResult::Applied
}

impl ForwardIndex {
    pub fn new() -> Self {
        Self {
            accounts: RwLock::new(HashMap::new()),
            campaigns: RwLock::new(HashMap::new()),
            units: RwLock::new(HashMap::new()),
            creatives: RwLock::new(HashMap::new()),
            targets: RwLock::new(HashMap::new()),
            version: AtomicU64::new(0),
        }
    }

    pub fn get_account(&self, id: u64) -> Option<Arc<Account>> {
        self.accounts.read().get(&id).cloned()
    }

    pub fn get_campaign(&self, id: u64) -> Option<Arc<Campaign>> {
        self.campaigns.read().get(&id).cloned()
    }

    pub fn get_unit(&self, id: u64) -> Option<Arc<Unit>> {
        self.units.read().get(&id).cloned()
    }

    pub fn get_creative(&self, id: u64) -> Option<Arc<Creative>> {
        self.creatives.read().get(&id).cloned()
    }

    pub fn get_target(&self, id: u64) -> Option<Arc<Target>> {
        self.targets.read().get(&id).cloned()
    }

    pub fn upsert_account(&self, rec: Account) -> ApplyResult {
        upsert_into(
            &self.accounts,
            rec.account_id,
            rec.version,
            rec,
            |r| r.version,
            &self.version,
        )
    }

    pub fn upsert_campaign(&self, rec: Campaign) -> ApplyResult {
        upsert_into(
            &self.campaigns,
            rec.campaign_id,
            rec.version,
            rec,
            |r| r.version,
            &self.version,
        )
    }

    pub fn upsert_unit(&self, rec: Unit) -> ApplyResult {
        upsert_into(
            &self.units,
            rec.unit_id,
            rec.version,
            rec,
            |r| r.version,
            &self.version,
        )
    }

    pub fn upsert_creative(&self, rec: Creative) -> ApplyResult {
        upsert_into(
            &self.creatives,
            rec.creative_id,
            rec.version,
            rec,
            |r| r.version,
            &self.version,
        )
    }

    pub fn upsert_target(&self, rec: Target) -> ApplyResult {
        upsert_into(
            &self.targets,
            rec.target_id,
            rec.version,
            rec,
            |r| r.version,
            &self.version,
        )
    }

    pub fn delete(&self, table: TableType, id: u64, version: i64) -> ApplyResult {
        match table {
            TableType::TableAccount => {
                delete_from(&self.accounts, id, version, |r| r.version, &self.version)
            }
            TableType::TableCampaign => {
                delete_from(&self.campaigns, id, version, |r| r.version, &self.version)
            }
            TableType::TableUnit => {
                delete_from(&self.units, id, version, |r| r.version, &self.version)
            }
            TableType::TableCreative => {
                delete_from(&self.creatives, id, version, |r| r.version, &self.version)
            }
            TableType::TableTarget => {
                delete_from(&self.targets, id, version, |r| r.version, &self.version)
            }
            TableType::TableUnknown => ApplyResult::NotFound,
        }
    }

    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    pub fn counts(&self) -> ForwardCounts {
        let a = self.accounts.read();
        let c = self.campaigns.read();
        let u = self.units.read();
        let cr = self.creatives.read();
        let t = self.targets.read();
        ForwardCounts {
            accounts: a.len() as u64,
            campaigns: c.len() as u64,
            units: u.len() as u64,
            creatives: cr.len() as u64,
            targets: t.len() as u64,
        }
    }

    /// 获取一致的四层正排与定向表全量快照。
    pub fn snapshot(&self) -> ForwardSnapshot {
        let a = self.accounts.read();
        let c = self.campaigns.read();
        let u = self.units.read();
        let cr = self.creatives.read();
        let t = self.targets.read();
        let version = self.version.load(Ordering::Acquire);
        let total_counts = ForwardCounts {
            accounts: a.len() as u64,
            campaigns: c.len() as u64,
            units: u.len() as u64,
            creatives: cr.len() as u64,
            targets: t.len() as u64,
        };
        ForwardSnapshot {
            accounts: a.clone(),
            campaigns: c.clone(),
            units: u.clone(),
            creatives: cr.clone(),
            targets: t.clone(),
            total_counts,
            version,
        }
    }

    /// 仅获取单个逻辑分片相关的单元、创意及其引用的客户/计划/定向表，大幅降低单次分片重建拷贝开销。
    pub fn snapshot_shard(&self, shard_id: usize, num_shards: usize) -> ForwardSnapshot {
        let a = self.accounts.read();
        let c = self.campaigns.read();
        let u = self.units.read();
        let cr = self.creatives.read();
        let t = self.targets.read();
        let version = self.version.load(Ordering::Acquire);
        let total_counts = ForwardCounts {
            accounts: a.len() as u64,
            campaigns: c.len() as u64,
            units: u.len() as u64,
            creatives: cr.len() as u64,
            targets: t.len() as u64,
        };

        let mut units = HashMap::new();
        let mut campaigns = HashMap::new();
        let mut accounts = HashMap::new();
        let mut targets = HashMap::new();
        for (&uid, unit) in u.iter() {
            if shard_of(uid, num_shards) != shard_id {
                continue;
            }
            units.insert(uid, Arc::clone(unit));
            if unit.target_id != 0 {
                if let Some(tgt) = t.get(&unit.target_id) {
                    targets
                        .entry(unit.target_id)
                        .or_insert_with(|| Arc::clone(tgt));
                }
            }
            if let Some(camp) = c.get(&unit.campaign_id) {
                campaigns
                    .entry(unit.campaign_id)
                    .or_insert_with(|| Arc::clone(camp));
                if let Some(acc) = a.get(&camp.account_id) {
                    accounts
                        .entry(camp.account_id)
                        .or_insert_with(|| Arc::clone(acc));
                }
            }
        }

        let mut creatives = HashMap::new();
        for (&cid, creative) in cr.iter() {
            if shard_of(creative.unit_id, num_shards) == shard_id {
                creatives.insert(cid, Arc::clone(creative));
            }
        }

        ForwardSnapshot {
            accounts,
            campaigns,
            units,
            creatives,
            targets,
            total_counts,
            version,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::model::{OpType, Status};

    fn make_account(id: u64, version: i64) -> Account {
        Account {
            account_id: id,
            status: Status::Enabled as i32,
            name: format!("acc-{id}"),
            balance: 100,
            version,
            ..Default::default()
        }
    }

    #[test]
    fn upsert_and_delete_version_checks() {
        let fwd = ForwardIndex::new();
        assert_eq!(fwd.upsert_account(make_account(1, 10)), ApplyResult::Applied);
        assert_eq!(fwd.version(), 1);
        assert_eq!(fwd.upsert_account(make_account(1, 9)), ApplyResult::Stale);
        assert_eq!(fwd.version(), 1);
        assert_eq!(fwd.upsert_account(make_account(1, 10)), ApplyResult::Applied);
        assert_eq!(fwd.version(), 2);
        assert_eq!(fwd.delete(TableType::TableAccount, 1, 9), ApplyResult::Stale);
        assert_eq!(
            fwd.delete(TableType::TableAccount, 1, 11),
            ApplyResult::Applied
        );
        assert_eq!(fwd.counts().accounts, 0);
        assert_eq!(
            fwd.delete(TableType::TableAccount, 1, 12),
            ApplyResult::NotFound
        );
        assert_eq!(fwd.upsert_account(make_account(2, 50)), ApplyResult::Applied);
        assert_eq!(
            fwd.delete(TableType::TableAccount, 2, 0),
            ApplyResult::Applied
        );
        assert_eq!(fwd.counts().accounts, 0);

        let t = Target {
            target_id: 7,
            age: vec![1, 2],
            version: 5,
            ..Default::default()
        };
        assert_eq!(fwd.upsert_target(t.clone()), ApplyResult::Applied);
        assert_eq!(fwd.counts().targets, 1);
        assert_eq!(
            fwd.upsert_target(Target {
                version: 4,
                ..t.clone()
            }),
            ApplyResult::Stale
        );
        assert_eq!(fwd.delete(TableType::TableTarget, 7, 5), ApplyResult::Applied);
        assert_eq!(fwd.counts().targets, 0);
    }

    #[test]
    fn delta_ring_truncation_detection() {
        let ring = DeltaRing::new(2);
        let mk = |id| UpdateMessage {
            op: OpType::OpDelete as i32,
            table: TableType::TableCreative as i32,
            id,
            version: 1,
            record: None,
        };
        assert_eq!(ring.push(mk(1)), 1);
        assert_eq!(ring.push(mk(2)), 2);
        let (msgs, trunc) = ring.since(0);
        assert!(!trunc);
        assert_eq!(msgs.len(), 2);

        assert_eq!(ring.push(mk(3)), 3);
        let (msgs2, trunc2) = ring.since(0);
        assert!(trunc2);
        assert_eq!(msgs2.len(), 2);
        let (msgs3, trunc3) = ring.since(1);
        assert!(!trunc3);
        assert_eq!(msgs3.len(), 2);
    }
}
