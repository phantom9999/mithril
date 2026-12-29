use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use arc_swap::ArcSwap;
use prost::Message;
use rdkafka::config::ClientConfig;
use rdkafka::consumer::{Consumer, StreamConsumer};
use rdkafka::message::Message as KafkaMessage;
use rdkafka::{Offset, TopicPartitionList};
use tokio::sync::{oneshot, watch};
use tracing::{error, info, warn};

use crate::config::KafkaConfig;
use crate::forward::{ApplyResult, DeltaRing, ForwardIndex};
use crate::inverted::now_unix_ms;
use crate::metrics::Metrics;
use crate::pb::model::{SnapshotMeta, UpdateMessage};
use crate::sharded_index::ShardedIndex;

/// 启动 Kafka 增量更新消费者：
/// 1. 查询各分区高水位线 `high_watermark`，追平增量后通过 `ready_tx` 通知服务打开 gRPC 端口；
/// 2. 追平后进入稳态消费循环：同步写入正排、`DeltaRing` 与分片倒排的三层更新路径。
#[allow(clippy::too_many_arguments)]
pub async fn run_consumer(
    cfg: KafkaConfig,
    meta: Option<SnapshotMeta>,
    forward: Arc<ArcSwap<ForwardIndex>>,
    index: Arc<ShardedIndex>,
    delta_ring: Arc<DeltaRing>,
    metrics: Arc<Metrics>,
    ready_tx: oneshot::Sender<()>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let group_id = format!(
        "{}-{}-{}",
        cfg.group_id_prefix,
        std::process::id(),
        now_unix_ms()
    );
    let mut client_cfg = ClientConfig::new();
    client_cfg
        .set("bootstrap.servers", &cfg.brokers)
        .set("group.id", &group_id)
        .set("enable.auto.commit", "false")
        .set("auto.offset.reset", &cfg.auto_offset_reset);
    for (k, v) in &cfg.properties {
        client_cfg.set(k, v);
    }

    let consumer: StreamConsumer = client_cfg
        .create()
        .context("创建 Kafka StreamConsumer 失败")?;

    let metadata = consumer
        .fetch_metadata(Some(&cfg.topic), Duration::from_secs(10))
        .with_context(|| format!("获取 Kafka topic 元信息失败: {}", cfg.topic))?;
    let Some(topic_meta) = metadata.topics().first() else {
        bail!("Kafka topic 不存在: {}", cfg.topic);
    };
    let partitions: Vec<i32> = topic_meta.partitions().iter().map(|p| p.id()).collect();
    if partitions.is_empty() {
        bail!("Kafka topic 没有可用分区: {}", cfg.topic);
    }

    let mut tpl = TopicPartitionList::new();
    let offset_mode = match meta.as_ref() {
        Some(m) if m.kafka_topic == cfg.topic && !m.offsets.is_empty() => {
            let by_part: HashMap<i32, i64> =
                m.offsets.iter().map(|o| (o.partition, o.offset)).collect();
            for &p in &partitions {
                let offset = match by_part.get(&p) {
                    Some(&o) => Offset::Offset(o),
                    None => Offset::Beginning,
                };
                tpl.add_partition_offset(&cfg.topic, p, offset)?;
            }
            "snapshot_offsets"
        }
        Some(m) if m.snapshot_ts_ms > 0 => {
            let target_ts = (m.snapshot_ts_ms - cfg.replay_margin_ms).max(0);
            for &p in &partitions {
                tpl.add_partition_offset(&cfg.topic, p, Offset::Offset(target_ts))?;
            }
            tpl = consumer
                .offsets_for_times(tpl, Duration::from_secs(10))
                .context("按时间戳查询 Kafka offset 失败")?;
            "snapshot_timestamp"
        }
        _ => {
            let fallback = if cfg.auto_offset_reset == "latest" {
                Offset::End
            } else {
                Offset::Beginning
            };
            for &p in &partitions {
                tpl.add_partition_offset(&cfg.topic, p, fallback)?;
            }
            "auto_offset_reset"
        }
    };

    consumer
        .assign(&tpl)
        .with_context(|| format!("assign Kafka 分区失败: {}", cfg.topic))?;

    // 查询各分区高水位线，计算冷启动追平目标
    let mut pending_partitions: HashSet<i32> = HashSet::new();
    let mut target_hwm: HashMap<i32, i64> = HashMap::new();
    let max_lag = cfg.catchup_max_lag.max(0);
    for &p in &partitions {
        let (low, high) = consumer
            .fetch_watermarks(&cfg.topic, p, Duration::from_secs(10))
            .with_context(|| format!("获取分区 {p} watermark 失败"))?;
        let start_offset = tpl
            .find_partition(&cfg.topic, p)
            .map(|e| match e.offset() {
                Offset::Offset(o) => o,
                Offset::Beginning => low,
                Offset::End => high,
                _ => low,
            })
            .unwrap_or(low);
        if high > low && start_offset + max_lag < high {
            target_hwm.insert(p, high);
            pending_partitions.insert(p);
        }
    }

    info!(
        topic = %cfg.topic,
        group_id = %group_id,
        partitions = ?partitions,
        offset_mode,
        pending_catchup = ?pending_partitions,
        "Kafka 增量消费者已启动"
    );

    let mut ready_tx = Some(ready_tx);
    if pending_partitions.is_empty() {
        info!("Kafka 所有分区已处于最新水位，直接放行服务启动");
        if let Some(tx) = ready_tx.take() {
            let _ = tx.send(());
        }
    }

    let catchup_deadline = Instant::now() + Duration::from_millis(cfg.catchup_timeout_ms);

    loop {
        if !pending_partitions.is_empty() && Instant::now() >= catchup_deadline {
            warn!(
                remaining = ?pending_partitions,
                timeout_ms = cfg.catchup_timeout_ms,
                "Kafka 冷启动追平超时，先行开放 gRPC 服务并继续追平"
            );
            pending_partitions.clear();
            if let Some(tx) = ready_tx.take() {
                let _ = tx.send(());
            }
        }

        let recv_wait = if !pending_partitions.is_empty() {
            Some(catchup_deadline.saturating_duration_since(Instant::now()))
        } else {
            None
        };

        tokio::select! {
            _ = shutdown.changed() => {
                info!("收到关闭信号，Kafka 消费者退出");
                break;
            }
            _ = async {
                if let Some(d) = recv_wait {
                    tokio::time::sleep(d).await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
            msg = consumer.recv() => {
                match msg {
                    Ok(m) => {
                        let part = m.partition();
                        let off = m.offset();
                        if let Some(payload) = m.payload() {
                            match UpdateMessage::decode(payload) {
                                Ok(update) => {
                                    delta_ring.push(update.clone());
                                    let fwd = forward.load();
                                    match index.apply_update_and_notify(&fwd, update) {
                                        Ok(ApplyResult::Applied) => {
                                            metrics.kafka_applied.fetch_add(1, Ordering::Relaxed);
                                        }
                                        Ok(ApplyResult::Stale) | Ok(ApplyResult::NotFound) => {
                                            metrics.kafka_stale.fetch_add(1, Ordering::Relaxed);
                                        }
                                        Err(e) => {
                                            metrics.kafka_errors.fetch_add(1, Ordering::Relaxed);
                                            warn!(error = %e, partition = part, offset = off, "应用增量消息失败");
                                        }
                                    }
                                }
                                Err(e) => {
                                    metrics.kafka_errors.fetch_add(1, Ordering::Relaxed);
                                    warn!(error = %e, partition = part, offset = off, "解码 UpdateMessage 失败");
                                }
                            }
                        } else {
                            warn!(partition = part, offset = off, "Kafka 消息 payload 为空，跳过");
                            metrics.kafka_errors.fetch_add(1, Ordering::Relaxed);
                        }

                        if pending_partitions.contains(&part) {
                            if let Some(&hwm) = target_hwm.get(&part) {
                                if off + 1 + max_lag >= hwm {
                                    pending_partitions.remove(&part);
                                    info!(partition = part, offset = off, hwm, "Kafka 分区追平完成");
                                    if pending_partitions.is_empty() {
                                        info!("Kafka 全部分区追平完成，通知打开 gRPC 端口");
                                        if let Some(tx) = ready_tx.take() {
                                            let _ = tx.send(());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        metrics.kafka_errors.fetch_add(1, Ordering::Relaxed);
                        error!(error = %e, "Kafka 接收消息失败");
                    }
                }
            }
        }
    }

    Ok(())
}
