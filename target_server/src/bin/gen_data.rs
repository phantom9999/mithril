use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use target_server::inverted::now_unix_ms;
use target_server::pb::model::{
    Account, AuditStatus, Campaign, Creative, SnapshotMeta, Status, Target, Unit,
};
use target_server::snapshot::{self, SnapshotData};

#[derive(Debug, Parser)]
#[command(name = "gen_data", about = "生成广告定向全量快照与 Kafka 增量测试数据")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// 生成 length-delimited protobuf 全量快照文件
    Snapshot {
        #[arg(long, default_value = "data/snapshot.pb")]
        out: PathBuf,
        #[arg(long, default_value_t = 100)]
        accounts: u64,
        #[arg(long, default_value_t = 5)]
        campaigns_per: u64,
        #[arg(long, default_value_t = 4)]
        units_per: u64,
        #[arg(long, default_value_t = 5)]
        creatives_per: u64,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// 向 Kafka 发送随机增量更新消息（需启用 kafka feature）
    #[cfg(feature = "kafka")]
    Produce {
        #[arg(long, default_value = "127.0.0.1:9092")]
        brokers: String,
        #[arg(long, default_value = "ad_update")]
        topic: String,
        #[arg(long, default_value_t = 100)]
        count: usize,
        #[arg(long, default_value_t = 99)]
        seed: u64,
    },
}

const SIZES: &[(u32, u32)] = &[(640, 360), (720, 1280), (1280, 720), (300, 250)];

fn random_status(rng: &mut StdRng) -> i32 {
    if rng.gen_ratio(9, 10) {
        Status::Enabled as i32
    } else if rng.gen_bool(0.7) {
        Status::Paused as i32
    } else {
        Status::Deleted as i32
    }
}

fn random_audit_status(rng: &mut StdRng) -> i32 {
    if rng.gen_ratio(92, 100) {
        AuditStatus::AuditApproved as i32
    } else if rng.gen_bool(0.6) {
        AuditStatus::AuditPending as i32
    } else {
        AuditStatus::AuditRejected as i32
    }
}

fn rand_vals(rng: &mut StdRng, prob_percent: u32, lo: u64, hi: u64, max_count: u64) -> Vec<u64> {
    if rng.gen_range(0..100) >= prob_percent {
        return Vec::new();
    }
    let span = hi - lo + 1;
    let n = rng.gen_range(1..=span.min(max_count));
    (0..n).map(|_| rng.gen_range(lo..=hi)).collect()
}

fn random_target(rng: &mut StdRng, target_id: u64, version: i64) -> Target {
    let hour = if rng.gen_range(0..100) < 20 {
        let n = rng.gen_range(4..=12);
        (0..n).map(|_| rng.gen_range(0..=23)).collect()
    } else {
        Vec::new()
    };
    Target {
        target_id,
        age: rand_vals(rng, 20, 1, 6, 4),
        gender: rand_vals(rng, 20, 1, 2, 2),
        region: rand_vals(rng, 20, 1, 50, 4),
        exclude_region: rand_vals(rng, 10, 1, 50, 4),
        interest: rand_vals(rng, 20, 100, 199, 4),
        exclude_interest: rand_vals(rng, 10, 100, 199, 4),
        crowd: rand_vals(rng, 20, 1000, 1049, 4),
        exclude_crowd: rand_vals(rng, 10, 1000, 1049, 4),
        os: rand_vals(rng, 20, 1, 3, 2),
        network: rand_vals(rng, 20, 1, 4, 3),
        carrier: rand_vals(rng, 20, 1, 3, 2),
        device_brand: rand_vals(rng, 20, 1, 20, 4),
        app_category: rand_vals(rng, 20, 1, 30, 4),
        slot: rand_vals(rng, 20, 1, 20, 4),
        hour,
        weekday: rand_vals(rng, 20, 1, 7, 4),
        version,
    }
}

fn random_budget(rng: &mut StdRng, exhaust_percent: u32) -> (i64, i64) {
    if rng.gen_bool(0.5) {
        return (0, rng.gen_range(0..=50_000));
    }
    let budget = rng.gen_range(10_000..=1_000_000);
    let cost = if rng.gen_range(0..100) < exhaust_percent {
        budget + rng.gen_range(0..=10_000)
    } else {
        rng.gen_range(0..budget)
    };
    (budget, cost)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    match args.cmd {
        Cmd::Snapshot {
            out,
            accounts: acc_n,
            campaigns_per,
            units_per,
            creatives_per,
            seed,
        } => {
            let mut rng = StdRng::seed_from_u64(seed);
            let now = now_unix_ms();
            let mut data = SnapshotData {
                meta: Some(SnapshotMeta {
                    snapshot_ts_ms: now,
                    kafka_topic: "ad_update".into(),
                    offsets: Vec::new(),
                }),
                accounts: Vec::with_capacity(acc_n as usize),
                ..Default::default()
            };

            let mut camp_id = 1u64;
            let mut unit_id = 1u64;
            let mut cr_id = 1u64;

            for acc_id in 1..=acc_n {
                let balance = if rng.gen_ratio(95, 100) {
                    rng.gen_range(10_000..=10_000_000)
                } else {
                    0
                };
                data.accounts.push(Account {
                    account_id: acc_id,
                    status: random_status(&mut rng),
                    name: format!("account_{acc_id}"),
                    company: format!("company_{acc_id}"),
                    industry_id: rng.gen_range(1..=30),
                    balance,
                    version: 1,
                });

                for _ in 0..campaigns_per {
                    let (begin_time, end_time) = if rng.gen_ratio(1, 10) {
                        (now - 3_600_000, now + 86_400_000)
                    } else if rng.gen_ratio(1, 30) {
                        // 少量未来计划用于观察时间边界
                        (now + 3_600_000, now + 86_400_000)
                    } else {
                        (0, 0)
                    };
                    let (daily_budget, today_cost) = random_budget(&mut rng, 10);
                    data.campaigns.push(Campaign {
                        campaign_id: camp_id,
                        account_id: acc_id,
                        status: random_status(&mut rng),
                        name: format!("campaign_{camp_id}"),
                        promotion_type: rng.gen_range(1..=4),
                        begin_time,
                        end_time,
                        daily_budget,
                        today_cost,
                        version: 1,
                    });

                    for _ in 0..units_per {
                        let roll = rng.gen_range(0..100);
                        let target_id = if roll < 5 {
                            // ~5% 不限定向
                            0
                        } else if roll < 6 {
                            // ~1% 指向缺失的定向表，演示 TARGET_MISSING
                            10_000_000 + unit_id
                        } else {
                            data.targets.push(random_target(&mut rng, unit_id, 1));
                            unit_id
                        };
                        let (u_budget, u_cost) = random_budget(&mut rng, 5);
                        data.units.push(Unit {
                            unit_id,
                            campaign_id: camp_id,
                            status: random_status(&mut rng),
                            name: format!("unit_{unit_id}"),
                            target_id,
                            bid_type: rng.gen_range(1..=3),
                            bid: rng.gen_range(50..=5000),
                            daily_budget: u_budget,
                            today_cost: u_cost,
                            version: 1,
                        });

                        for _ in 0..creatives_per {
                            let (width, height) = SIZES[rng.gen_range(0..SIZES.len())];
                            data.creatives.push(Creative {
                                creative_id: cr_id,
                                unit_id,
                                status: random_status(&mut rng),
                                audit_status: random_audit_status(&mut rng),
                                title: format!("creative_{cr_id}"),
                                creative_type: rng.gen_range(1..=4),
                                width,
                                height,
                                material_url: format!("https://cdn.example.com/ad/{cr_id}.jpg"),
                                landing_url: format!("https://landing.example.com/p/{cr_id}"),
                                version: 1,
                            });
                            cr_id += 1;
                        }
                        unit_id += 1;
                    }
                    camp_id += 1;
                }
            }

            snapshot::write(&out, &data)?;
            println!(
                "已生成快照 {} (accounts={}, campaigns={}, units={}, creatives={}, targets={}, seed={})",
                out.display(),
                data.accounts.len(),
                data.campaigns.len(),
                data.units.len(),
                data.creatives.len(),
                data.targets.len(),
                seed
            );
        }
        #[cfg(feature = "kafka")]
        Cmd::Produce {
            brokers,
            topic,
            count,
            seed,
        } => {
            use prost::Message;
            use rdkafka::config::ClientConfig;
            use rdkafka::producer::{FutureProducer, FutureRecord};
            use std::time::Duration;
            use target_server::pb::model::{
                update_message::Record, OpType, TableType, UpdateMessage,
            };

            let producer: FutureProducer = ClientConfig::new()
                .set("bootstrap.servers", &brokers)
                .create()?;
            let mut rng = StdRng::seed_from_u64(seed);
            let mut sent = 0usize;
            for i in 0..count {
                let ver = 100 + i as i64;
                let (key, msg) = match rng.gen_range(0..10) {
                    0..=3 => {
                        // Target UPSERT
                        let target_id = rng.gen_range(1..=2000u64);
                        (
                            format!("target-{target_id}"),
                            UpdateMessage {
                                op: OpType::OpUpsert as i32,
                                table: TableType::TableTarget as i32,
                                id: target_id,
                                version: ver,
                                record: Some(Record::Target(random_target(
                                    &mut rng, target_id, ver,
                                ))),
                            },
                        )
                    }
                    4..=5 => {
                        // Campaign UPSERT（模拟预算消耗更新）
                        let camp_id = rng.gen_range(1..=500u64);
                        let (daily_budget, today_cost) = random_budget(&mut rng, 30);
                        (
                            format!("campaign-{camp_id}"),
                            UpdateMessage {
                                op: OpType::OpUpsert as i32,
                                table: TableType::TableCampaign as i32,
                                id: camp_id,
                                version: ver,
                                record: Some(Record::Campaign(Campaign {
                                    campaign_id: camp_id,
                                    account_id: ((camp_id - 1) / 5) + 1,
                                    status: Status::Enabled as i32,
                                    name: format!("campaign_{camp_id}_v{ver}"),
                                    promotion_type: rng.gen_range(1..=4),
                                    daily_budget,
                                    today_cost,
                                    version: ver,
                                    ..Default::default()
                                })),
                            },
                        )
                    }
                    6..=8 => {
                        // Creative UPSERT
                        let cr_id = rng.gen_range(1..=10000u64);
                        let unit_id = rng.gen_range(1..=2000u64);
                        let (width, height) = SIZES[rng.gen_range(0..SIZES.len())];
                        (
                            format!("creative-{cr_id}"),
                            UpdateMessage {
                                op: OpType::OpUpsert as i32,
                                table: TableType::TableCreative as i32,
                                id: cr_id,
                                version: ver,
                                record: Some(Record::Creative(Creative {
                                    creative_id: cr_id,
                                    unit_id,
                                    status: random_status(&mut rng),
                                    audit_status: random_audit_status(&mut rng),
                                    title: format!("creative_{cr_id}_v{ver}"),
                                    creative_type: rng.gen_range(1..=4),
                                    width,
                                    height,
                                    material_url: format!("https://cdn.example.com/ad/{cr_id}.jpg"),
                                    landing_url: format!("https://landing.example.com/p/{cr_id}"),
                                    version: ver,
                                })),
                            },
                        )
                    }
                    _ => {
                        // Creative DELETE
                        let cr_id = rng.gen_range(1..=10000u64);
                        (
                            format!("creative-{cr_id}"),
                            UpdateMessage {
                                op: OpType::OpDelete as i32,
                                table: TableType::TableCreative as i32,
                                id: cr_id,
                                version: ver,
                                record: None,
                            },
                        )
                    }
                };
                let payload = msg.encode_to_vec();
                producer
                    .send(
                        FutureRecord::to(&topic).key(&key).payload(&payload),
                        Duration::from_secs(5),
                    )
                    .await
                    .map_err(|(e, _)| anyhow::anyhow!("发送 Kafka 消息失败: {e}"))?;
                sent += 1;
            }
            println!("已向 topic={topic} brokers={brokers} 发送 {sent} 条增量更新消息");
        }
    }
    Ok(())
}
