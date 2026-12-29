use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tokio::sync::Mutex;

use target_server::pb::service::target_service_client::TargetServiceClient;
use target_server::pb::service::{FeatureValues, IndexStatsRequest, TargetRequest};

#[derive(Debug, Parser)]
#[command(name = "client", about = "广告定向过滤 gRPC 客户端与压测工具")]
struct Args {
    /// gRPC 服务地址
    #[arg(long, default_value = "http://127.0.0.1:50061")]
    addr: String,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// 单次定向过滤查询
    Filter {
        /// 候选创意 ID 列表，逗号分隔，如 1,2,3
        #[arg(long)]
        candidates: String,
        /// 用户特征，格式 name=v1,v2，可多次指定
        #[arg(long = "user")]
        user: Vec<String>,
        /// 请求特征，格式 name=v1,v2，可多次指定
        #[arg(long = "req")]
        req: Vec<String>,
        /// 返回被过滤原因
        #[arg(long)]
        debug: bool,
        /// 业务过滤：最低出价
        #[arg(long, default_value_t = 0)]
        min_bid: i64,
        /// 业务过滤：出价排序截断数量（0 不限制）
        #[arg(long, default_value_t = 0)]
        top_k: u32,
        /// 业务过滤：同客户最多保留条数（0 不限制）
        #[arg(long, default_value_t = 0)]
        max_per_account: u32,
        /// 业务过滤：屏蔽行业 ID（逗号分隔）
        #[arg(long, default_value = "")]
        blocked_industries: String,
    },
    /// 查询服务与索引统计信息
    Stats,
    /// 并发压测 Filter 接口
    Bench {
        #[arg(long, default_value_t = 10000)]
        requests: usize,
        #[arg(long, default_value_t = 16)]
        concurrency: usize,
        #[arg(long, default_value_t = 500)]
        num_candidates: usize,
        #[arg(long, default_value_t = 10000)]
        max_id: u64,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        min_bid: i64,
        #[arg(long, default_value_t = 0)]
        top_k: u32,
    },
}

fn parse_ids(s: &str) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<u64>().with_context(|| format!("非法 ID: {p}"))?);
    }
    Ok(out)
}

fn parse_features(items: &[String]) -> Result<HashMap<String, FeatureValues>> {
    let mut map = HashMap::new();
    for item in items {
        let Some((name, vals_str)) = item.split_once('=') else {
            bail!("特征参数格式错误，应为 name=v1,v2: {item}");
        };
        let values = parse_ids(vals_str)?;
        map.insert(name.trim().to_string(), FeatureValues { values });
    }
    Ok(map)
}

fn fv(vals: Vec<u64>) -> FeatureValues {
    FeatureValues { values: vals }
}

fn make_random_request(rng: &mut StdRng, req_idx: usize, num_candidates: usize, max_id: u64) -> TargetRequest {
    let candidate_ids: Vec<u64> = (0..num_candidates)
        .map(|_| rng.gen_range(1..=max_id.max(1)))
        .collect();

    let mut user_features = HashMap::new();
    user_features.insert("age".into(), fv(vec![rng.gen_range(1..=6)]));
    user_features.insert("gender".into(), fv(vec![rng.gen_range(1..=2)]));
    user_features.insert("region".into(), fv(vec![rng.gen_range(1..=50)]));
    let interest_n = rng.gen_range(1..=4);
    let interests: Vec<u64> = (0..interest_n).map(|_| rng.gen_range(100..=199)).collect();
    user_features.insert("interest".into(), fv(interests));
    let crowd_n = rng.gen_range(0..=3);
    if crowd_n > 0 {
        let crowds: Vec<u64> = (0..crowd_n).map(|_| rng.gen_range(1000..=1049)).collect();
        user_features.insert("crowd".into(), fv(crowds));
    }

    let mut request_features = HashMap::new();
    request_features.insert("os".into(), fv(vec![rng.gen_range(1..=3)]));
    request_features.insert("network".into(), fv(vec![rng.gen_range(1..=4)]));
    request_features.insert("carrier".into(), fv(vec![rng.gen_range(1..=3)]));
    request_features.insert("device_brand".into(), fv(vec![rng.gen_range(1..=20)]));
    request_features.insert("app_category".into(), fv(vec![rng.gen_range(1..=30)]));
    request_features.insert("slot".into(), fv(vec![rng.gen_range(1..=20)]));
    request_features.insert("hour".into(), fv(vec![rng.gen_range(0..=23)]));
    request_features.insert("weekday".into(), fv(vec![rng.gen_range(1..=7)]));

    TargetRequest {
        request_id: format!("bench-{req_idx}"),
        candidate_ids,
        user_features,
        request_features,
        debug: false,
        ..Default::default()
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let mut client = TargetServiceClient::connect(args.addr.clone())
        .await
        .with_context(|| format!("连接 gRPC 服务失败: {}", args.addr))?;

    match args.cmd {
        Cmd::Filter {
            candidates,
            user,
            req,
            debug,
            min_bid,
            top_k,
            max_per_account,
            blocked_industries,
        } => {
            let candidate_ids = parse_ids(&candidates)?;
            let user_features = parse_features(&user)?;
            let request_features = parse_features(&req)?;
            let blocked_ind: Vec<u32> = parse_ids(&blocked_industries)?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            let resp = client
                .filter(TargetRequest {
                    request_id: "cli-1".into(),
                    candidate_ids,
                    user_features,
                    request_features,
                    debug,
                    blocked_industries: blocked_ind,
                    min_bid,
                    max_per_account,
                    top_k,
                    ..Default::default()
                })
                .await?
                .into_inner();
            println!(
                "index_version={} build_ts_ms={} passed_count={} passed_ids={:?}",
                resp.index_version,
                resp.index_build_ts_ms,
                resp.passed_ids.len(),
                resp.passed_ids
            );
            if debug && !resp.filtered.is_empty() {
                println!("filtered ({}):", resp.filtered.len());
                for d in resp.filtered {
                    println!("  creative_id={} reason={}", d.creative_id, d.reason);
                }
            }
        }
        Cmd::Stats => {
            let s = client.get_index_stats(IndexStatsRequest {}).await?.into_inner();
            println!("index_version        = {}", s.index_version);
            println!("build_ts_ms          = {}", s.build_ts_ms);
            println!("build_cost_ms        = {}", s.build_cost_ms);
            println!("forward_version      = {}", s.forward_version);
            println!("account_count        = {}", s.account_count);
            println!("campaign_count       = {}", s.campaign_count);
            println!("unit_count           = {}", s.unit_count);
            println!("creative_count       = {}", s.creative_count);
            println!("valid_creative_count = {}", s.valid_creative_count);
            println!("target_count         = {}", s.target_count);
            println!("kafka_applied        = {}", s.kafka_applied);
            println!("kafka_stale          = {}", s.kafka_stale);
            println!("kafka_errors         = {}", s.kafka_errors);
            println!("rebuild_count        = {}", s.rebuild_count);
            println!("patch_count          = {}", s.patch_count);
            println!("full_reload_count    = {}", s.full_reload_count);
            println!("num_shards           = {}", s.num_shards);
            println!("ready                = {}", s.ready);
            println!("request_count        = {}", s.request_count);
            println!("dims ({}):", s.dims.len());
            for d in s.dims {
                println!(
                    "  {:10} source={:7} missing={:6} restricted={} inc_vals={} exc_vals={}",
                    d.name,
                    d.source,
                    d.missing,
                    d.restricted_count,
                    d.include_value_count,
                    d.exclude_value_count
                );
            }
        }
        Cmd::Bench {
            requests,
            concurrency,
            num_candidates,
            max_id,
            seed,
            min_bid,
            top_k,
        } => {
            let conc = concurrency.max(1);
            let total = requests.max(1);
            let base = total / conc;
            let rem = total % conc;
            let latencies = Arc::new(Mutex::new(Vec::<u64>::with_capacity(total)));
            let passed_sum = Arc::new(Mutex::new(0u64));
            let start = Instant::now();

            let mut handles = Vec::with_capacity(conc);
            for w in 0..conc {
                let count = base + usize::from(w < rem);
                let addr = args.addr.clone();
                let lat_c = Arc::clone(&latencies);
                let pass_c = Arc::clone(&passed_sum);
                handles.push(tokio::spawn(async move {
                    let mut cli = TargetServiceClient::connect(addr).await?;
                    let mut rng = StdRng::seed_from_u64(seed.wrapping_add(w as u64 * 1009));
                    let mut local_lats = Vec::with_capacity(count);
                    let mut local_passed = 0u64;
                    for i in 0..count {
                        let mut req = make_random_request(&mut rng, i, num_candidates, max_id);
                        req.min_bid = min_bid;
                        req.top_k = top_k;
                        let t0 = Instant::now();
                        let resp = cli.filter(req).await?.into_inner();
                        local_lats.push(t0.elapsed().as_micros() as u64);
                        local_passed += resp.passed_ids.len() as u64;
                    }
                    lat_c.lock().await.extend(local_lats);
                    *pass_c.lock().await += local_passed;
                    Ok::<(), anyhow::Error>(())
                }));
            }

            for h in handles {
                h.await??;
            }
            let elapsed = start.elapsed();
            let mut lats = latencies.lock().await;
            lats.sort_unstable();
            let sum_us: u128 = lats.iter().map(|&x| x as u128).sum();
            let n = lats.len() as u64;
            let avg_us = sum_us as f64 / n as f64;
            let p50_us = lats[((n as f64 * 0.50) as usize).min(lats.len() - 1)];
            let p99_us = lats[((n as f64 * 0.99) as usize).min(lats.len() - 1)];
            let qps = n as f64 / elapsed.as_secs_f64();
            let avg_passed = *passed_sum.lock().await as f64 / n as f64;

            println!("requests={} concurrency={} candidates={}", n, conc, num_candidates);
            println!("elapsed={:.3}s qps={:.1}", elapsed.as_secs_f64(), qps);
            println!(
                "latency_us: avg={:.1} p50={} p99={}",
                avg_us, p50_us, p99_us
            );
            println!("avg_passed={:.2}", avg_passed);
        }
    }

    Ok(())
}
