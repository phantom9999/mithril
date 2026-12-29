use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use clap::Parser;
use tokio::sync::watch;
use tokio::time::MissedTickBehavior;
use tonic::transport::Server;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use target_server::config::{self, DimRegistry};
use target_server::dag::CompiledDag;
use target_server::forward::{DeltaRing, ForwardIndex};
use target_server::inverted::now_unix_ms;
use target_server::metrics::Metrics;
use target_server::pb::service::target_service_server::TargetServiceServer;
use target_server::reloader::FullReloader;
use target_server::service::TargetServiceImpl;
use target_server::sharded_index::ShardedIndex;
use target_server::snapshot;

#[derive(Debug, Parser)]
#[command(name = "server", about = "广告定向过滤 gRPC 服务")]
struct Args {
    /// 配置文件路径
    #[arg(short, long, default_value = "conf/server.toml")]
    config: PathBuf,
}

fn file_mtime(path: &PathBuf) -> Option<SystemTime> {
    std::fs::metadata(path).ok().and_then(|m| m.modified().ok())
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let args = Args::parse();
    let cfg = config::load(&args.config)?;
    let dims = Arc::new(DimRegistry::from_configs(&cfg.dims));
    dims.validate()?;
    let dag = Arc::new(CompiledDag::compile(&cfg.dag)?);
    info!(
        dag_nodes = dag.node_count(),
        topo = ?dag.topo_names(),
        "业务过滤 DAG 编译完成"
    );

    let compute_threads = cfg.index.effective_compute_threads();
    let compute_pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(compute_threads)
            .thread_name(|i| format!("target-cpu-{i}"))
            .build()
            .context("构建 rayon 计算线程池失败")?,
    );
    info!(compute_threads, "独立纯内存计算线程池已创建");

    let initial_fwd = ForwardIndex::new();
    let snap_path = PathBuf::from(&cfg.snapshot.path);
    let last_mtime = file_mtime(&snap_path);
    let meta = if snap_path.exists() {
        snapshot::load(&snap_path, &initial_fwd)?
    } else {
        warn!(path = %snap_path.display(), "全量快照文件不存在，以空索引启动");
        None
    };

    let num_shards = cfg.index.effective_shards();
    let index = Arc::new(ShardedIndex::build_all(
        &initial_fwd,
        Arc::clone(&dims),
        num_shards,
        Duration::from_millis(cfg.index.reclaim_wait_ms),
        cfg.index.mutation_log_capacity,
        &compute_pool,
        now_unix_ms(),
    ));
    let stats = index.aggregate_stats();
    let counts = initial_fwd.counts();
    info!(
        num_shards,
        index_version = stats.index_version,
        valid_creatives = stats.valid_creative_count,
        creatives = counts.creatives,
        units = counts.units,
        targets = counts.targets,
        build_cost_ms = stats.build_cost_ms,
        "初始分片倒排索引构建完成"
    );

    let forward = Arc::new(ArcSwap::from_pointee(initial_fwd));
    let delta_ring = Arc::new(DeltaRing::new(cfg.index.delta_ring_capacity));
    let metrics = Arc::new(Metrics::new());
    let ready = Arc::new(AtomicBool::new(false));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // 启动 Kafka 增量消费并在开放 gRPC 端口前等待追平水位
    if cfg.kafka.enabled {
        #[cfg(feature = "kafka")]
        {
            let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
            let kcfg = cfg.kafka.clone();
            let kfwd = Arc::clone(&forward);
            let kidx = Arc::clone(&index);
            let kring = Arc::clone(&delta_ring);
            let kmetrics = Arc::clone(&metrics);
            let krx = shutdown_rx.clone();
            tokio::spawn(async move {
                if let Err(e) = target_server::kafka::run_consumer(
                    kcfg, meta, kfwd, kidx, kring, kmetrics, ready_tx, krx,
                )
                .await
                {
                    error!(error = %e, "Kafka 消费者异常退出");
                }
            });

            info!("等待 Kafka 增量追平完成...");
            if ready_rx.await.is_ok() {
                let fwd_snap = forward.load_full();
                let idx_c = Arc::clone(&index);
                let now = now_unix_ms();
                let (patched, rebuilt) =
                    tokio::task::spawn_blocking(move || idx_c.sync_dirty_shards(&fwd_snap, now))
                        .await??;
                info!(patched, rebuilt, "Kafka 追平后分片索引同步完成");
            } else {
                warn!("Kafka 消费者在发出就绪信号前退出，服务继续启动");
            }
        }
        #[cfg(not(feature = "kafka"))]
        {
            let _ = meta;
            error!("配置中 kafka.enabled=true，但当前二进制未启用 kafka feature 编译");
        }
    } else {
        let _ = meta;
        info!("Kafka 增量更新未启用");
    }

    ready.store(true, Ordering::Release);

    // 后台轻量增量同步任务（优先原地 patch，结构变化/排期到期回退单分片重建）
    {
        let rebuild_interval = Duration::from_millis(cfg.index.rebuild_interval_ms.max(50));
        let rfwd = Arc::clone(&forward);
        let ridx = Arc::clone(&index);
        let rmetrics = Arc::clone(&metrics);
        let mut rshutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(rebuild_interval);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = rshutdown.changed() => {
                        info!("收到关闭信号，分片增量同步任务退出");
                        break;
                    }
                    _ = ticker.tick() => {
                        let fwd_c = rfwd.load_full();
                        let idx_c = Arc::clone(&ridx);
                        let now = now_unix_ms();
                        let res = tokio::task::spawn_blocking(move || idx_c.sync_dirty_shards(&fwd_c, now)).await;
                        match res {
                            Ok(Ok((patched, rebuilt))) => {
                                if patched > 0 {
                                    rmetrics.patch_count.fetch_add(patched, Ordering::Relaxed);
                                }
                                if rebuilt > 0 {
                                    rmetrics.rebuild_count.fetch_add(rebuilt, Ordering::Relaxed);
                                }
                                if patched > 0 || rebuilt > 0 {
                                    info!(patched, rebuilt, "分片索引增量同步完成");
                                }
                            }
                            Ok(Err(e)) => error!(error = %e, "分片索引增量同步失败"),
                            Err(e) => error!(error = %e, "分片索引增量同步任务 panic"),
                        }
                    }
                }
            }
        });
    }

    // 2 小时周期全量快照文件监控 + 滚动热切换
    if cfg.snapshot.full_reload_interval_ms > 0 {
        let reloader = Arc::new(FullReloader::new(
            Arc::clone(&forward),
            Arc::clone(&index),
            Arc::clone(&delta_ring),
            Arc::clone(&metrics),
        ));
        let check_interval = Duration::from_millis(cfg.snapshot.check_interval_ms.max(1000));
        let min_interval = Duration::from_millis(cfg.snapshot.full_reload_interval_ms);
        let watch_path = snap_path.clone();
        let mut rshutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(check_interval);
            ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
            ticker.tick().await;
            let mut prev_mtime = last_mtime;
            let mut last_reload = Instant::now();
            loop {
                tokio::select! {
                    _ = rshutdown.changed() => {
                        info!("收到关闭信号，全量快照热重载任务退出");
                        break;
                    }
                    _ = ticker.tick() => {
                        if last_reload.elapsed() < min_interval {
                            continue;
                        }
                        let cur_mtime = file_mtime(&watch_path);
                        if cur_mtime.is_none() || cur_mtime == prev_mtime {
                            continue;
                        }
                        let r = Arc::clone(&reloader);
                        let p = watch_path.clone();
                        let now = now_unix_ms();
                        match tokio::task::spawn_blocking(move || r.reload_from_file(&p, now)).await {
                            Ok(Ok(_)) => {
                                prev_mtime = cur_mtime;
                                last_reload = Instant::now();
                            }
                            Ok(Err(e)) => error!(error = %e, "全量快照滚动热切换失败"),
                            Err(e) => error!(error = %e, "全量快照滚动热切换任务 panic"),
                        }
                    }
                }
            }
        });
    }

    let addr: SocketAddr = cfg
        .server
        .listen
        .parse()
        .with_context(|| format!("非法监听地址: {}", cfg.server.listen))?;
    let svc = TargetServiceImpl::new(
        Arc::clone(&index),
        Arc::clone(&dag),
        Arc::clone(&forward),
        Arc::clone(&metrics),
        Arc::clone(&compute_pool),
        Arc::clone(&ready),
    );
    info!(%addr, num_shards, compute_threads, "TargetService gRPC 服务启动");

    let shutdown_signal = async move {
        let _ = tokio::signal::ctrl_c().await;
        info!("收到 Ctrl-C，开始优雅退出");
        let _ = shutdown_tx.send(true);
    };

    Server::builder()
        .tcp_nodelay(true)
        .add_service(TargetServiceServer::new(svc))
        .serve_with_shutdown(addr, shutdown_signal)
        .await
        .context("gRPC 服务运行失败")?;

    Ok(())
}
