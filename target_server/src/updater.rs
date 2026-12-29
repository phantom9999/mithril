use anyhow::{bail, Result};

use crate::forward::{ApplyResult, ForwardIndex};
use crate::pb::model::{update_message::Record, OpType, TableType, UpdateMessage};

/// 将单条增量更新消息应用到正排索引（Kafka 消费者与测试共用）。
pub fn apply_update(fwd: &ForwardIndex, msg: UpdateMessage) -> Result<ApplyResult> {
    let op = OpType::try_from(msg.op).unwrap_or(OpType::OpUnknown);
    let table = TableType::try_from(msg.table).unwrap_or(TableType::TableUnknown);

    match op {
        OpType::OpUpsert => {
            let record = match msg.record {
                Some(r) => r,
                None => bail!(
                    "OP_UPSERT 消息缺少 record 字段 (table={table:?}, id={})",
                    msg.id
                ),
            };
            match (table, record) {
                (TableType::TableAccount, Record::Account(mut r)) => {
                    if msg.version != 0 && r.version == 0 {
                        r.version = msg.version;
                    }
                    Ok(fwd.upsert_account(r))
                }
                (TableType::TableCampaign, Record::Campaign(mut r)) => {
                    if msg.version != 0 && r.version == 0 {
                        r.version = msg.version;
                    }
                    Ok(fwd.upsert_campaign(r))
                }
                (TableType::TableUnit, Record::Unit(mut r)) => {
                    if msg.version != 0 && r.version == 0 {
                        r.version = msg.version;
                    }
                    Ok(fwd.upsert_unit(r))
                }
                (TableType::TableCreative, Record::Creative(mut r)) => {
                    if msg.version != 0 && r.version == 0 {
                        r.version = msg.version;
                    }
                    Ok(fwd.upsert_creative(r))
                }
                (TableType::TableTarget, Record::Target(mut r)) => {
                    if msg.version != 0 && r.version == 0 {
                        r.version = msg.version;
                    }
                    Ok(fwd.upsert_target(r))
                }
                (t, r) => bail!("OP_UPSERT 的 table ({t:?}) 与 record 类型不匹配: {r:?}"),
            }
        }
        OpType::OpDelete => {
            if table == TableType::TableUnknown {
                bail!("OP_DELETE 消息的 table 非法 (id={})", msg.id);
            }
            Ok(fwd.delete(table, msg.id, msg.version))
        }
        OpType::OpUnknown => bail!("未知的 UpdateMessage.op: {}", msg.op),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::model::{Account, Status, Target};

    #[test]
    fn mismatch_and_unknown_op_return_error() {
        let fwd = ForwardIndex::new();
        let acc = Account {
            account_id: 1,
            status: Status::Enabled as i32,
            name: "a".into(),
            balance: 100,
            version: 1,
            ..Default::default()
        };
        let bad_msg = UpdateMessage {
            op: OpType::OpUpsert as i32,
            table: TableType::TableCreative as i32,
            id: 1,
            version: 1,
            record: Some(Record::Account(acc)),
        };
        assert!(apply_update(&fwd, bad_msg).is_err());

        let unknown_op = UpdateMessage {
            op: OpType::OpUnknown as i32,
            table: TableType::TableAccount as i32,
            id: 1,
            version: 1,
            record: None,
        };
        assert!(apply_update(&fwd, unknown_op).is_err());
    }

    #[test]
    fn target_upsert_and_delete() {
        let fwd = ForwardIndex::new();
        let msg = UpdateMessage {
            op: OpType::OpUpsert as i32,
            table: TableType::TableTarget as i32,
            id: 10,
            version: 3,
            record: Some(Record::Target(Target {
                target_id: 10,
                age: vec![2, 3],
                ..Default::default()
            })),
        };
        assert_eq!(apply_update(&fwd, msg).unwrap(), ApplyResult::Applied);
        assert_eq!(fwd.counts().targets, 1);
        assert_eq!(
            fwd.snapshot().targets.get(&10).unwrap().version,
            3
        );
        let del = UpdateMessage {
            op: OpType::OpDelete as i32,
            table: TableType::TableTarget as i32,
            id: 10,
            version: 4,
            record: None,
        };
        assert_eq!(apply_update(&fwd, del).unwrap(), ApplyResult::Applied);
        assert_eq!(fwd.counts().targets, 0);
    }
}
