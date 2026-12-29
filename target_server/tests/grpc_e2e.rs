use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Server;

use target_server::config::{DagConfig, DimConfig, DimRegistry, DimSource, MissingPolicy};
use target_server::dag::CompiledDag;
use target_server::forward::ForwardIndex;
use target_server::inverted::now_unix_ms;
use target_server::metrics::Metrics;
use target_server::pb::model::{Account, AuditStatus, Campaign, Creative, Status, Target, Unit};
use target_server::pb::service::target_service_client::TargetServiceClient;
use target_server::pb::service::target_service_server::TargetServiceServer;
use target_server::pb::service::{FeatureValues, IndexStatsRequest, TargetRequest};
use target_server::service::TargetServiceImpl;
use target_server::sharded_index::ShardedIndex;

fn fv(vals: &[u64]) -> FeatureValues {
    FeatureValues {
        values: vals.to_vec(),
    }
}

#[tokio::test]
async fn grpc_sharded_filter_dag_and_stats_e2e() {
    let fwd = ForwardIndex::new();
    fwd.upsert_account(Account {
        account_id: 1,
        status: Status::Enabled as i32,
        name: "acc1".into(),
        industry_id: 3,
        balance: 50_000,
        version: 1,
        ..Default::default()
    });
    fwd.upsert_account(Account {
        account_id: 2,
        status: Status::Enabled as i32,
        name: "acc_blocked".into(),
        industry_id: 99,
        balance: 50_000,
        version: 1,
        ..Default::default()
    });
    fwd.upsert_campaign(Campaign {
        campaign_id: 10,
        account_id: 1,
        status: Status::Enabled as i32,
        name: "camp1".into(),
        version: 1,
        ..Default::default()
    });
    fwd.upsert_campaign(Campaign {
        campaign_id: 20,
        account_id: 2,
        status: Status::Enabled as i32,
        name: "camp_blocked".into(),
        version: 1,
        ..Default::default()
    });

    fwd.upsert_target(Target {
        target_id: 1,
        age: vec![2, 3],
        version: 1,
        ..Default::default()
    });
    fwd.upsert_target(Target {
        target_id: 2,
        exclude_region: vec![2],
        version: 1,
        ..Default::default()
    });
    fwd.upsert_target(Target {
        target_id: 3,
        age: vec![5],
        version: 1,
        ..Default::default()
    });

    for (unit_id, camp_id, target_id, cr_id, bid, ctype) in [
        (100u64, 10u64, 1u64, 1001u64, 500i64, 1u32),
        (101, 10, 2, 1002, 400, 1),
        (102, 10, 3, 1003, 400, 1),
        (103, 10, 1, 1004, 800, 1),
        (104, 20, 1, 1005, 900, 1), // blocked industry 99
        (105, 10, 1, 1006, 100, 1), // below min_bid 200
    ] {
        fwd.upsert_unit(Unit {
            unit_id,
            campaign_id: camp_id,
            status: Status::Enabled as i32,
            name: format!("unit_{unit_id}"),
            target_id,
            bid,
            version: 1,
            ..Default::default()
        });
        fwd.upsert_creative(Creative {
            creative_id: cr_id,
            unit_id,
            status: Status::Enabled as i32,
            audit_status: AuditStatus::AuditApproved as i32,
            creative_type: ctype,
            title: format!("cr_{cr_id}"),
            version: 1,
            ..Default::default()
        });
    }

    let dims = Arc::new(DimRegistry::from_configs(&[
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
    ]));
    dims.validate().unwrap();
    let dag = Arc::new(CompiledDag::compile(&DagConfig::default()).unwrap());
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    );
    let index = Arc::new(ShardedIndex::build_all(
        &fwd,
        dims,
        4,
        Duration::from_millis(50),
        64,
        &pool,
        now_unix_ms(),
    ));
    let forward = Arc::new(ArcSwap::from_pointee(fwd));
    let metrics = Arc::new(Metrics::new());
    let ready = Arc::new(AtomicBool::new(true));
    let svc = TargetServiceImpl::new(index, dag, forward, metrics, pool, ready);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let incoming = TcpListenerStream::new(listener);

    let server = tokio::spawn(async move {
        Server::builder()
            .tcp_nodelay(true)
            .add_service(TargetServiceServer::new(svc))
            .serve_with_incoming(incoming)
            .await
            .unwrap();
    });

    let mut client = TargetServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap();

    let mut user_features = HashMap::new();
    user_features.insert("age".into(), fv(&[3]));
    user_features.insert("region".into(), fv(&[2]));

    let resp = client
        .filter(TargetRequest {
            request_id: "e2e-1".into(),
            candidate_ids: vec![1003, 1002, 1001, 1004, 1005, 1006, 9999],
            user_features,
            request_features: HashMap::new(),
            debug: true,
            blocked_industries: vec![99],
            allowed_creative_types: vec![1],
            min_bid: 200,
            max_per_account: 1,
            top_k: 5,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();

    // account 1 限流 1 条：1001 先过定向且在 1004 前进入 dedup_cap，1004 被 BIZ_ACCOUNT_CAP 过滤
    assert_eq!(resp.passed_ids, vec![1001]);
    let rm: HashMap<u64, String> = resp
        .filtered
        .into_iter()
        .map(|d| (d.creative_id, d.reason))
        .collect();
    assert_eq!(rm.get(&1002).map(String::as_str), Some("DIM_EXCLUDE:region"));
    assert_eq!(rm.get(&1003).map(String::as_str), Some("DIM_INCLUDE:age"));
    assert_eq!(rm.get(&1004).map(String::as_str), Some("BIZ_ACCOUNT_CAP"));
    assert_eq!(
        rm.get(&1005).map(String::as_str),
        Some("BIZ_BLOCKED_INDUSTRY")
    );
    assert_eq!(rm.get(&1006).map(String::as_str), Some("BIZ_BELOW_MIN_BID"));
    assert_eq!(rm.get(&9999).map(String::as_str), Some("NOT_FOUND"));

    let stats = client
        .get_index_stats(IndexStatsRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(stats.account_count, 2);
    assert_eq!(stats.campaign_count, 2);
    assert_eq!(stats.unit_count, 6);
    assert_eq!(stats.creative_count, 6);
    assert_eq!(stats.target_count, 3);
    assert_eq!(stats.valid_creative_count, 6);
    assert_eq!(stats.num_shards, 4);
    assert!(stats.ready);
    assert_eq!(stats.request_count, 1);

    server.abort();
}
