use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwap;
use tokio::sync::oneshot;
use tonic::{Request, Response, Status};

use crate::dag::CompiledDag;
use crate::filter::filter_request;
use crate::forward::ForwardIndex;
use crate::metrics::Metrics;
use crate::pb::service::target_service_server::TargetService;
use crate::pb::service::{
    DimStat, IndexStatsRequest, IndexStatsResponse, TargetRequest, TargetResponse,
};
use crate::sharded_index::ShardedIndex;

pub struct TargetServiceImpl {
    index: Arc<ShardedIndex>,
    dag: Arc<CompiledDag>,
    forward: Arc<ArcSwap<ForwardIndex>>,
    metrics: Arc<Metrics>,
    compute_pool: Arc<rayon::ThreadPool>,
    ready: Arc<AtomicBool>,
}

impl TargetServiceImpl {
    pub fn new(
        index: Arc<ShardedIndex>,
        dag: Arc<CompiledDag>,
        forward: Arc<ArcSwap<ForwardIndex>>,
        metrics: Arc<Metrics>,
        compute_pool: Arc<rayon::ThreadPool>,
        ready: Arc<AtomicBool>,
    ) -> Self {
        Self {
            index,
            dag,
            forward,
            metrics,
            compute_pool,
            ready,
        }
    }
}

#[tonic::async_trait]
impl TargetService for TargetServiceImpl {
    async fn filter(
        &self,
        request: Request<TargetRequest>,
    ) -> Result<Response<TargetResponse>, Status> {
        let req = request.into_inner();
        let candidate_in = req.candidate_ids.len() as u64;
        let index = Arc::clone(&self.index);
        let dag = Arc::clone(&self.dag);
        let (tx, rx) = oneshot::channel();

        // 将纯内存定向 + 业务过滤 DAG 提交到独立 rayon 线程池，彻底隔离 Tokio 网络 I/O
        self.compute_pool.spawn(move || {
            let resp = filter_request(&index, &dag, &req);
            let _ = tx.send(resp);
        });

        let resp = rx
            .await
            .map_err(|_| Status::internal("计算线程池执行任务异常中断"))?;

        self.metrics.request_count.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .candidate_in
            .fetch_add(candidate_in, Ordering::Relaxed);
        self.metrics
            .passed_out
            .fetch_add(resp.passed_ids.len() as u64, Ordering::Relaxed);

        Ok(Response::new(resp))
    }

    async fn get_index_stats(
        &self,
        _request: Request<IndexStatsRequest>,
    ) -> Result<Response<IndexStatsResponse>, Status> {
        let agg = self.index.aggregate_stats();
        let counts = self.forward.load().counts();
        let dims = agg
            .first_shard_dims
            .into_iter()
            .enumerate()
            .map(|(i, (name, source, missing))| DimStat {
                name,
                restricted_count: agg.dims_restricted[i],
                include_value_count: agg.dims_inc_vals[i],
                exclude_value_count: agg.dims_exc_vals[i],
                source,
                missing,
            })
            .collect();

        Ok(Response::new(IndexStatsResponse {
            index_version: agg.index_version,
            build_ts_ms: agg.build_ts_ms,
            build_cost_ms: agg.build_cost_ms,
            forward_version: agg.forward_version,
            account_count: counts.accounts,
            campaign_count: counts.campaigns,
            unit_count: counts.units,
            creative_count: counts.creatives,
            valid_creative_count: agg.valid_creative_count,
            dims,
            kafka_applied: self.metrics.kafka_applied.load(Ordering::Relaxed),
            kafka_stale: self.metrics.kafka_stale.load(Ordering::Relaxed),
            kafka_errors: self.metrics.kafka_errors.load(Ordering::Relaxed),
            rebuild_count: self.metrics.rebuild_count.load(Ordering::Relaxed),
            request_count: self.metrics.request_count.load(Ordering::Relaxed),
            target_count: counts.targets,
            num_shards: self.index.num_shards() as u32,
            patch_count: self.metrics.patch_count.load(Ordering::Relaxed),
            full_reload_count: self.metrics.full_reload_count.load(Ordering::Relaxed),
            ready: self.ready.load(Ordering::Acquire),
        }))
    }
}
