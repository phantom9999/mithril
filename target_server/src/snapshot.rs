use std::path::Path;

use anyhow::{Context, Result};
use prost::bytes::{Buf, Bytes};
use prost::Message;
use tracing::info;

use crate::forward::ForwardIndex;
use crate::pb::model::{
    snapshot_entry::Entry, Account, Campaign, Creative, SnapshotEntry, SnapshotMeta, Target, Unit,
};

/// 全量快照数据集（四层正排 + 专用定向表 + 元信息）。
#[derive(Debug, Default)]
pub struct SnapshotData {
    pub meta: Option<SnapshotMeta>,
    pub accounts: Vec<Account>,
    pub campaigns: Vec<Campaign>,
    pub units: Vec<Unit>,
    pub creatives: Vec<Creative>,
    pub targets: Vec<Target>,
}

/// 从 length-delimited protobuf 快照文件加载四层正排与定向表数据，返回可选的元信息。
pub fn load(path: impl AsRef<Path>, fwd: &ForwardIndex) -> Result<Option<SnapshotMeta>> {
    let p = path.as_ref();
    let raw = std::fs::read(p).with_context(|| format!("读取快照文件失败: {}", p.display()))?;
    let mut buf = Bytes::from(raw);

    let mut meta = None;
    let (mut acc_n, mut camp_n, mut unit_n, mut cr_n, mut tgt_n) = (0u64, 0u64, 0u64, 0u64, 0u64);
    while buf.has_remaining() {
        let entry = SnapshotEntry::decode_length_delimited(&mut buf)
            .with_context(|| format!("解码快照条目失败: {}", p.display()))?;
        match entry.entry {
            Some(Entry::Meta(m)) => meta = Some(m),
            Some(Entry::Account(a)) => {
                fwd.upsert_account(a);
                acc_n += 1;
            }
            Some(Entry::Campaign(c)) => {
                fwd.upsert_campaign(c);
                camp_n += 1;
            }
            Some(Entry::Unit(u)) => {
                fwd.upsert_unit(u);
                unit_n += 1;
            }
            Some(Entry::Creative(cr)) => {
                fwd.upsert_creative(cr);
                cr_n += 1;
            }
            Some(Entry::Target(t)) => {
                fwd.upsert_target(t);
                tgt_n += 1;
            }
            None => {}
        }
    }
    info!(
        path = %p.display(),
        accounts = acc_n,
        campaigns = camp_n,
        units = unit_n,
        creatives = cr_n,
        targets = tgt_n,
        has_meta = meta.is_some(),
        "全量快照加载完成"
    );
    Ok(meta)
}

/// 将元信息、四层广告正排与定向表写入 length-delimited protobuf 快照文件。
pub fn write(path: impl AsRef<Path>, data: &SnapshotData) -> Result<()> {
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("创建快照目录失败: {}", parent.display()))?;
        }
    }

    let mut out = Vec::new();
    let mut push = |entry: Entry| -> Result<()> {
        let msg = SnapshotEntry { entry: Some(entry) };
        msg.encode_length_delimited(&mut out)?;
        Ok(())
    };

    if let Some(m) = &data.meta {
        push(Entry::Meta(m.clone()))?;
    }
    for a in &data.accounts {
        push(Entry::Account(a.clone()))?;
    }
    for c in &data.campaigns {
        push(Entry::Campaign(c.clone()))?;
    }
    for u in &data.units {
        push(Entry::Unit(u.clone()))?;
    }
    for cr in &data.creatives {
        push(Entry::Creative(cr.clone()))?;
    }
    for t in &data.targets {
        push(Entry::Target(t.clone()))?;
    }

    std::fs::write(p, &out).with_context(|| format!("写入快照文件失败: {}", p.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::ForwardCounts;
    use crate::pb::model::{AuditStatus, PartitionOffset, Status};

    #[test]
    fn snapshot_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "target_server_snap_test_{}",
            std::process::id()
        ));
        let path = dir.join("snapshot.pb");

        let meta = SnapshotMeta {
            snapshot_ts_ms: 1_700_000_000_000,
            kafka_topic: "ad_update".into(),
            offsets: vec![PartitionOffset {
                partition: 0,
                offset: 42,
            }],
        };
        let data = SnapshotData {
            meta: Some(meta.clone()),
            accounts: vec![Account {
                account_id: 1,
                status: Status::Enabled as i32,
                name: "a1".into(),
                balance: 1000,
                version: 5,
                ..Default::default()
            }],
            campaigns: vec![Campaign {
                campaign_id: 10,
                account_id: 1,
                status: Status::Enabled as i32,
                name: "c1".into(),
                version: 5,
                ..Default::default()
            }],
            units: vec![Unit {
                unit_id: 100,
                campaign_id: 10,
                status: Status::Enabled as i32,
                name: "u1".into(),
                target_id: 500,
                bid: 500,
                version: 5,
                ..Default::default()
            }],
            creatives: vec![Creative {
                creative_id: 1000,
                unit_id: 100,
                status: Status::Enabled as i32,
                audit_status: AuditStatus::AuditApproved as i32,
                title: "cr1".into(),
                creative_type: 1,
                version: 5,
                ..Default::default()
            }],
            targets: vec![Target {
                target_id: 500,
                age: vec![2, 3],
                exclude_region: vec![9],
                version: 5,
                ..Default::default()
            }],
        };

        write(&path, &data).unwrap();
        let fwd = ForwardIndex::new();
        let loaded_meta = load(&path, &fwd).unwrap().unwrap();
        assert_eq!(loaded_meta.snapshot_ts_ms, meta.snapshot_ts_ms);
        assert_eq!(loaded_meta.kafka_topic, "ad_update");
        assert_eq!(loaded_meta.offsets.len(), 1);
        assert_eq!(loaded_meta.offsets[0].offset, 42);
        assert_eq!(
            fwd.counts(),
            ForwardCounts {
                accounts: 1,
                campaigns: 1,
                units: 1,
                creatives: 1,
                targets: 1,
            }
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
