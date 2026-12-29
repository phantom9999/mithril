use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use anyhow::{bail, Result};
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::config::DagConfig;
use crate::pb::service::TargetRequest;

/// 经过定向过滤与正排 SOA 查表后流入业务过滤 DAG 的候选创意（紧凑 Copy 结构）。
#[derive(Debug, Clone, Copy)]
pub struct DagCandidate {
    pub creative_id: u64,
    pub orig_idx: usize,
    pub creative_type: u32,
    pub width: u32,
    pub height: u32,
    pub unit_id: u64,
    pub campaign_id: u64,
    pub account_id: u64,
    pub industry_id: u32,
    pub bid: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DagOp {
    /// 媒体行业与客户黑名单过滤
    MediaBlock,
    /// 广告位要求的创意类型与尺寸过滤
    CreativeSpec,
    /// 底价过滤（unit.bid >= req.min_bid）
    BidFloor,
    /// 同客户 / 同计划频次上限去重
    DedupCap,
    /// 按出价降序排序并按 top_k 截断
    BidRankTruncate,
}

impl DagOp {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "media_block" => Ok(DagOp::MediaBlock),
            "creative_spec" => Ok(DagOp::CreativeSpec),
            "bid_floor" => Ok(DagOp::BidFloor),
            "dedup_cap" => Ok(DagOp::DedupCap),
            "bid_rank_truncate" => Ok(DagOp::BidRankTruncate),
            other => bail!("未知的 DAG 算子类型: {other}"),
        }
    }

    pub fn is_parallel_predicate(self) -> bool {
        matches!(
            self,
            DagOp::MediaBlock | DagOp::CreativeSpec | DagOp::BidFloor
        )
    }
}

#[derive(Debug, Clone)]
pub struct CompiledNode {
    pub name: String,
    pub op: DagOp,
}

#[derive(Debug, Clone)]
struct NodeState {
    /// 存活候选在输入 `candidates` 切片中的下标（保持顺序；经 BidRankTruncate 后按 bid 降序）
    alive: Vec<usize>,
    /// 本节点及上游累计淘汰的 `(orig_idx_in_candidates, reason)`
    rejected: Vec<(usize, &'static str)>,
}

/// 请求期纯内存业务过滤 DAG（启动期用 `petgraph` 判环+拓扑排序，运行期在 `rayon` 线程池执行）。
#[derive(Debug)]
pub struct CompiledDag {
    nodes: Vec<CompiledNode>,
    topo_order: Vec<usize>,
    in_degrees: Vec<u32>,
    dependents: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    roots: Vec<usize>,
    has_parallel_branches: bool,
    parallel_threshold: usize,
    chunk_size: usize,
}

impl CompiledDag {
    pub fn compile(cfg: &DagConfig) -> Result<Self> {
        let enabled: Vec<_> = cfg.nodes.iter().filter(|n| n.enabled).collect();
        let mut graph = DiGraph::<CompiledNode, ()>::new();
        let mut name_to_idx: FxHashMap<String, NodeIndex> = FxHashMap::default();

        for node in &enabled {
            if name_to_idx.contains_key(&node.name) {
                bail!("DAG 节点名称重复: {}", node.name);
            }
            let op = DagOp::parse(&node.op)?;
            let idx = graph.add_node(CompiledNode {
                name: node.name.clone(),
                op,
            });
            name_to_idx.insert(node.name.clone(), idx);
        }

        for node in &enabled {
            let to = name_to_idx[&node.name];
            for dep in &node.deps {
                let Some(&from) = name_to_idx.get(dep) else {
                    bail!("DAG 节点 '{}' 依赖了不存在或未启用的节点 '{}'", node.name, dep);
                };
                graph.add_edge(from, to, ());
            }
        }

        let sorted = toposort(&graph, None)
            .map_err(|cycle| anyhow::anyhow!("DAG 存在环，涉及节点: {:?}", graph[cycle.node_id()].name))?;

        let n = sorted.len();
        let mut nodes = Vec::with_capacity(n);
        let mut old_to_new: FxHashMap<NodeIndex, usize> = FxHashMap::default();
        for (new_idx, old_idx) in sorted.iter().enumerate() {
            old_to_new.insert(*old_idx, new_idx);
            nodes.push(graph[*old_idx].clone());
        }

        let mut in_degrees = vec![0u32; n];
        let mut dependents = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (new_idx, old_idx) in sorted.iter().enumerate() {
            for edge in graph.neighbors_directed(*old_idx, petgraph::Direction::Incoming) {
                let p = old_to_new[&edge];
                preds[new_idx].push(p);
                dependents[p].push(new_idx);
                in_degrees[new_idx] += 1;
            }
            preds[new_idx].sort_unstable();
        }
        let roots: Vec<usize> = (0..n).filter(|&i| in_degrees[i] == 0).collect();

        // 若同一拓扑层出现多个无依赖分支或根数 > 1，则具备图级并行条件
        let has_parallel_branches = roots.len() > 1 || dependents.iter().any(|d| d.len() > 1);
        let topo_order: Vec<usize> = (0..n).collect();

        Ok(Self {
            nodes,
            topo_order,
            in_degrees,
            dependents,
            preds,
            roots,
            has_parallel_branches,
            parallel_threshold: cfg.parallel_threshold,
            chunk_size: cfg.chunk_size.max(16),
        })
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn topo_names(&self) -> Vec<&str> {
        self.topo_order
            .iter()
            .map(|&i| self.nodes[i].name.as_str())
            .collect()
    }

    /// 执行编译好的业务过滤 DAG，返回 `(通过的创意 ID 列表, [(orig_idx, reason)])`。
    /// 第二个返回值的元祖首元素是输入 `candidates` 元素的 `orig_idx`（方便与定向阶段原因合并排序）。
    pub fn execute(
        &self,
        candidates: &[DagCandidate],
        req: &TargetRequest,
        debug: bool,
    ) -> (Vec<u64>, Vec<(usize, &'static str)>) {
        if candidates.is_empty() {
            return (Vec::new(), Vec::new());
        }
        if self.nodes.is_empty() {
            return (candidates.iter().map(|c| c.creative_id).collect(), Vec::new());
        }

        let n = self.nodes.len();
        let all_indices: Vec<usize> = (0..candidates.len()).collect();

        if !self.has_parallel_branches || candidates.len() < self.parallel_threshold {
            let mut outputs: Vec<Option<NodeState>> = vec![None; n];
            for &node_idx in &self.topo_order {
                let input = self.merge_inputs(
                    node_idx,
                    &all_indices,
                    candidates.len(),
                    |p| outputs[p].as_ref().unwrap(),
                    debug,
                );
                let out = eval_node(self.nodes[node_idx].op, input, candidates, req, self.chunk_size, debug);
                outputs[node_idx] = Some(out);
            }
            self.collect_final(candidates, outputs.into_iter().map(Option::unwrap).collect(), debug)
        } else {
            // 图级并行：使用 rayon::scope + AtomicU32 剩余入度计数 + OnceLock 零 unsafe 写一次读多次槽位
            let slots: Vec<OnceLock<NodeState>> = (0..n).map(|_| OnceLock::new()).collect();
            let remaining: Vec<AtomicU32> = self
                .in_degrees
                .iter()
                .map(|&d| AtomicU32::new(d))
                .collect();

            rayon::scope(|s| {
                for &root in &self.roots {
                    self.spawn_node(s, root, &slots, &remaining, &all_indices, candidates, req, debug);
                }
            });

            let outputs: Vec<NodeState> = slots
                .into_iter()
                .map(|cell| cell.into_inner().expect("DAG 节点未执行完成"))
                .collect();
            self.collect_final(candidates, outputs, debug)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_node<'scope>(
        &'scope self,
        scope: &rayon::Scope<'scope>,
        node_idx: usize,
        slots: &'scope [OnceLock<NodeState>],
        remaining: &'scope [AtomicU32],
        all_indices: &'scope [usize],
        candidates: &'scope [DagCandidate],
        req: &'scope TargetRequest,
        debug: bool,
    ) {
        scope.spawn(move |s| {
            let input = self.merge_inputs(
                node_idx,
                all_indices,
                candidates.len(),
                |p| slots[p].get().expect("前驱节点结果缺失"),
                debug,
            );
            let out = eval_node(
                self.nodes[node_idx].op,
                input,
                candidates,
                req,
                self.chunk_size,
                debug,
            );
            let _ = slots[node_idx].set(out);

            for &dep in &self.dependents[node_idx] {
                if remaining[dep].fetch_sub(1, Ordering::AcqRel) == 1 {
                    self.spawn_node(s, dep, slots, remaining, all_indices, candidates, req, debug);
                }
            }
        });
    }

    fn merge_inputs<'a, F>(
        &self,
        node_idx: usize,
        all_indices: &[usize],
        total_len: usize,
        get_state: F,
        debug: bool,
    ) -> NodeState
    where
        F: Fn(usize) -> &'a NodeState,
    {
        let preds = &self.preds[node_idx];
        if preds.is_empty() {
            return NodeState {
                alive: all_indices.to_vec(),
                rejected: Vec::new(),
            };
        }
        if preds.len() == 1 {
            return get_state(preds[0]).clone();
        }

        // 多前驱 fan-in：所有前驱均存活的候选才继续向下游流转；顺序遵循首个前驱顺序
        let mut alive_counts = vec![0u32; total_len];
        let mut first_reason: Vec<Option<&'static str>> = if debug {
            vec![None; total_len]
        } else {
            Vec::new()
        };
        for &p in preds {
            let st = get_state(p);
            for &idx in &st.alive {
                alive_counts[idx] += 1;
            }
            if debug {
                for &(idx, reason) in &st.rejected {
                    if first_reason[idx].is_none() {
                        first_reason[idx] = Some(reason);
                    }
                }
            }
        }
        let need = preds.len() as u32;
        let alive = get_state(preds[0])
            .alive
            .iter()
            .copied()
            .filter(|&idx| alive_counts[idx] == need)
            .collect();
        let rejected = if debug {
            first_reason
                .into_iter()
                .enumerate()
                .filter_map(|(i, r)| r.map(|reason| (i, reason)))
                .collect()
        } else {
            Vec::new()
        };
        NodeState { alive, rejected }
    }

    fn collect_final(
        &self,
        candidates: &[DagCandidate],
        outputs: Vec<NodeState>,
        debug: bool,
    ) -> (Vec<u64>, Vec<(usize, &'static str)>) {
        // 汇集所有汇节点（出度为 0）的结果
        let sinks: Vec<usize> = self
            .dependents
            .iter()
            .enumerate()
            .filter(|(_, d)| d.is_empty())
            .map(|(i, _)| i)
            .collect();
        let mut state = if sinks.len() == 1 {
            outputs[sinks[0]].clone()
        } else {
            let all: Vec<usize> = (0..candidates.len()).collect();
            let mut fake_preds_counts = vec![0u32; candidates.len()];
            let mut reasons: Vec<Option<&'static str>> = if debug {
                vec![None; candidates.len()]
            } else {
                Vec::new()
            };
            for &s in &sinks {
                for &idx in &outputs[s].alive {
                    fake_preds_counts[idx] += 1;
                }
                if debug {
                    for &(idx, r) in &outputs[s].rejected {
                        if reasons[idx].is_none() {
                            reasons[idx] = Some(r);
                        }
                    }
                }
            }
            let need = sinks.len() as u32;
            let alive = all
                .into_iter()
                .filter(|&i| fake_preds_counts[i] == need)
                .collect();
            let rejected = if debug {
                reasons
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, r)| r.map(|reason| (i, reason)))
                    .collect()
            } else {
                Vec::new()
            };
            NodeState { alive, rejected }
        };

        let passed = state
            .alive
            .into_iter()
            .map(|i| candidates[i].creative_id)
            .collect();
        let filtered = if debug {
            state
                .rejected
                .drain(..)
                .map(|(i, r)| (candidates[i].orig_idx, r))
                .collect()
        } else {
            Vec::new()
        };
        (passed, filtered)
    }
}

fn eval_node(
    op: DagOp,
    mut state: NodeState,
    candidates: &[DagCandidate],
    req: &TargetRequest,
    chunk_size: usize,
    debug: bool,
) -> NodeState {
    if state.alive.is_empty() {
        return state;
    }

    match op {
        DagOp::MediaBlock => {
            if req.blocked_industries.is_empty() && req.blocked_accounts.is_empty() {
                return state;
            }
            let ind_set: FxHashSet<u32> = req.blocked_industries.iter().copied().collect();
            let acc_set: FxHashSet<u64> = req.blocked_accounts.iter().copied().collect();
            eval_predicate(state, candidates, chunk_size, debug, |c| {
                if !ind_set.is_empty() && ind_set.contains(&c.industry_id) {
                    Some("BIZ_BLOCKED_INDUSTRY")
                } else if !acc_set.is_empty() && acc_set.contains(&c.account_id) {
                    Some("BIZ_BLOCKED_ACCOUNT")
                } else {
                    None
                }
            })
        }
        DagOp::CreativeSpec => {
            let check_type = !req.allowed_creative_types.is_empty();
            let check_size = req.required_width > 0 && req.required_height > 0;
            if !check_type && !check_size {
                return state;
            }
            let allowed: FxHashSet<u32> = req.allowed_creative_types.iter().copied().collect();
            let rw = req.required_width;
            let rh = req.required_height;
            eval_predicate(state, candidates, chunk_size, debug, |c| {
                if check_type && !allowed.contains(&c.creative_type) {
                    Some("BIZ_CREATIVE_TYPE")
                } else if check_size && (c.width != rw || c.height != rh) {
                    Some("BIZ_CREATIVE_SIZE")
                } else {
                    None
                }
            })
        }
        DagOp::BidFloor => {
            if req.min_bid <= 0 {
                return state;
            }
            let floor = req.min_bid;
            eval_predicate(state, candidates, chunk_size, debug, |c| {
                if c.bid < floor {
                    Some("BIZ_BELOW_MIN_BID")
                } else {
                    None
                }
            })
        }
        DagOp::DedupCap => {
            if req.max_per_account == 0 && req.max_per_campaign == 0 {
                return state;
            }
            let mut acc_cnt: FxHashMap<u64, u32> = FxHashMap::default();
            let mut camp_cnt: FxHashMap<u64, u32> = FxHashMap::default();
            let mut kept = Vec::with_capacity(state.alive.len());
            for idx in state.alive {
                let c = &candidates[idx];
                if req.max_per_account > 0 {
                    let cnt = acc_cnt.get(&c.account_id).copied().unwrap_or(0);
                    if cnt >= req.max_per_account {
                        if debug {
                            state.rejected.push((idx, "BIZ_ACCOUNT_CAP"));
                        }
                        continue;
                    }
                }
                if req.max_per_campaign > 0 {
                    let cnt = camp_cnt.get(&c.campaign_id).copied().unwrap_or(0);
                    if cnt >= req.max_per_campaign {
                        if debug {
                            state.rejected.push((idx, "BIZ_CAMPAIGN_CAP"));
                        }
                        continue;
                    }
                }
                if req.max_per_account > 0 {
                    *acc_cnt.entry(c.account_id).or_default() += 1;
                }
                if req.max_per_campaign > 0 {
                    *camp_cnt.entry(c.campaign_id).or_default() += 1;
                }
                kept.push(idx);
            }
            state.alive = kept;
            state
        }
        DagOp::BidRankTruncate => {
            if req.top_k == 0 {
                return state;
            }
            let k = req.top_k as usize;
            // 按出价降序、原始顺序升序稳定排序
            state.alive.sort_by(|&a, &b| {
                candidates[b]
                    .bid
                    .cmp(&candidates[a].bid)
                    .then_with(|| candidates[a].orig_idx.cmp(&candidates[b].orig_idx))
            });
            if state.alive.len() > k {
                let dropped = state.alive.split_off(k);
                if debug {
                    for idx in dropped {
                        state.rejected.push((idx, "BIZ_TRUNCATED"));
                    }
                }
            }
            state
        }
    }
}

fn eval_predicate<F>(
    mut state: NodeState,
    candidates: &[DagCandidate],
    chunk_size: usize,
    debug: bool,
    pred: F,
) -> NodeState
where
    F: Fn(&DagCandidate) -> Option<&'static str> + Sync,
{
    type ChunkOut = (Vec<usize>, Vec<(usize, &'static str)>);
    if state.alive.len() >= chunk_size * 2 {
        let parts: Vec<ChunkOut> = state
            .alive
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut kept = Vec::with_capacity(chunk.len());
                let mut rej = Vec::new();
                for &idx in chunk {
                    match pred(&candidates[idx]) {
                        None => kept.push(idx),
                        Some(r) => {
                            if debug {
                                rej.push((idx, r));
                            }
                        }
                    }
                }
                (kept, rej)
            })
            .collect();
        let mut kept = Vec::new();
        for (k, r) in parts {
            kept.extend(k);
            if debug {
                state.rejected.extend(r);
            }
        }
        state.alive = kept;
    } else {
        let mut kept = Vec::with_capacity(state.alive.len());
        for idx in state.alive {
            match pred(&candidates[idx]) {
                None => kept.push(idx),
                Some(r) => {
                    if debug {
                        state.rejected.push((idx, r));
                    }
                }
            }
        }
        state.alive = kept;
    }
    state
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn assert_impl<T: Send + Sync>() {}
    assert_impl::<CompiledDag>();
    assert_impl::<HashSet<u64>>();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DagNodeConfig;

    #[allow(clippy::too_many_arguments)]
    fn mk_cand(idx: usize, acc: u64, camp: u64, ind: u32, ctype: u32, w: u32, h: u32, bid: i64) -> DagCandidate {
        DagCandidate {
            creative_id: (idx + 1) as u64,
            orig_idx: idx,
            creative_type: ctype,
            width: w,
            height: h,
            unit_id: (idx + 100) as u64,
            campaign_id: camp,
            account_id: acc,
            industry_id: ind,
            bid,
        }
    }

    #[test]
    fn compile_rejects_cycle_unknown_op_and_dep() {
        let cycle = DagConfig {
            nodes: vec![
                DagNodeConfig {
                    name: "a".into(),
                    op: "bid_floor".into(),
                    deps: vec!["b".into()],
                    enabled: true,
                },
                DagNodeConfig {
                    name: "b".into(),
                    op: "media_block".into(),
                    deps: vec!["a".into()],
                    enabled: true,
                },
            ],
            ..Default::default()
        };
        assert!(CompiledDag::compile(&cycle).is_err());

        let unknown_op = DagConfig {
            nodes: vec![DagNodeConfig {
                name: "x".into(),
                op: "no_such_op".into(),
                deps: vec![],
                enabled: true,
            }],
            ..Default::default()
        };
        assert!(CompiledDag::compile(&unknown_op).is_err());

        let unknown_dep = DagConfig {
            nodes: vec![DagNodeConfig {
                name: "x".into(),
                op: "bid_floor".into(),
                deps: vec!["missing".into()],
                enabled: true,
            }],
            ..Default::default()
        };
        assert!(CompiledDag::compile(&unknown_dep).is_err());
    }

    #[test]
    fn all_ops_and_parallel_matches_sequential() {
        let cands = vec![
            mk_cand(0, 1, 10, 5, 1, 640, 360, 500),  // blocked industry 5
            mk_cand(1, 2, 20, 1, 1, 640, 360, 900),  // pass (bid 900)
            mk_cand(2, 2, 20, 1, 1, 640, 360, 800),  // account cap
            mk_cand(3, 3, 30, 1, 2, 640, 360, 700),  // creative type
            mk_cand(4, 4, 40, 1, 1, 300, 250, 700),  // creative size
            mk_cand(5, 5, 50, 1, 1, 640, 360, 50),   // below min_bid
            mk_cand(6, 6, 60, 1, 1, 640, 360, 600),  // pass (bid 600)
            mk_cand(7, 7, 70, 1, 1, 640, 360, 400),  // truncated by top_k=2
            mk_cand(8, 8, 80, 1, 1, 640, 360, 1200), // blocked account 8
        ];
        let req = TargetRequest {
            blocked_industries: vec![5],
            blocked_accounts: vec![8],
            allowed_creative_types: vec![1],
            required_width: 640,
            required_height: 360,
            min_bid: 100,
            max_per_account: 1,
            max_per_campaign: 1,
            top_k: 2,
            debug: true,
            ..Default::default()
        };

        let seq_dag = CompiledDag::compile(&DagConfig {
            parallel_threshold: usize::MAX,
            ..Default::default()
        })
        .unwrap();
        let par_dag = CompiledDag::compile(&DagConfig {
            parallel_threshold: 1,
            chunk_size: 16,
            ..Default::default()
        })
        .unwrap();

        let (seq_pass, mut seq_rej) = seq_dag.execute(&cands, &req, true);
        let (par_pass, mut par_rej) = par_dag.execute(&cands, &req, true);
        seq_rej.sort_by_key(|&(i, _)| i);
        par_rej.sort_by_key(|&(i, _)| i);

        assert_eq!(seq_pass, vec![2, 7]); // creative_id 2 (bid 900), 7 (bid 600)
        assert_eq!(seq_pass, par_pass);
        assert_eq!(seq_rej, par_rej);

        let rm: FxHashMap<usize, &'static str> = seq_rej.into_iter().collect();
        assert_eq!(rm.get(&0).copied(), Some("BIZ_BLOCKED_INDUSTRY"));
        assert_eq!(rm.get(&2).copied(), Some("BIZ_ACCOUNT_CAP"));
        assert_eq!(rm.get(&3).copied(), Some("BIZ_CREATIVE_TYPE"));
        assert_eq!(rm.get(&4).copied(), Some("BIZ_CREATIVE_SIZE"));
        assert_eq!(rm.get(&5).copied(), Some("BIZ_BELOW_MIN_BID"));
        assert_eq!(rm.get(&7).copied(), Some("BIZ_TRUNCATED"));
        assert_eq!(rm.get(&8).copied(), Some("BIZ_BLOCKED_ACCOUNT"));
    }
}
