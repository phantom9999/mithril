use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context};
use serde::Deserialize;

use crate::target_fields::is_target_dim;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(default)]
pub struct ServerConfig {
    pub server: ListenConfig,
    pub snapshot: SnapshotConfig,
    pub index: IndexConfig,
    pub kafka: KafkaConfig,
    pub dag: DagConfig,
    pub dims: Vec<DimConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ListenConfig {
    pub listen: String,
}

impl Default for ListenConfig {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:50061".to_string(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct SnapshotConfig {
    pub path: String,
    /// 周期检测并滚动加载新全量快照的最小间隔（毫秒；0 表示禁用）
    pub full_reload_interval_ms: u64,
    /// 轮询快照文件 mtime 的检查周期（毫秒）
    pub check_interval_ms: u64,
}

impl Default for SnapshotConfig {
    fn default() -> Self {
        Self {
            path: "data/snapshot.pb".to_string(),
            full_reload_interval_ms: 7_200_000,
            check_interval_ms: 10_000,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct IndexConfig {
    pub num_shards: usize,
    pub rebuild_interval_ms: u64,
    pub reclaim_wait_ms: u64,
    /// 独立 rayon 纯 CPU 计算线程池大小（0 表示按可用核数自动设置）
    pub compute_threads: usize,
    pub delta_ring_capacity: usize,
    pub mutation_log_capacity: usize,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            num_shards: 4,
            rebuild_interval_ms: 200,
            reclaim_wait_ms: 500,
            compute_threads: 0,
            delta_ring_capacity: 65_536,
            mutation_log_capacity: 4_096,
        }
    }
}

impl IndexConfig {
    pub fn effective_shards(&self) -> usize {
        self.num_shards.max(1)
    }

    pub fn effective_compute_threads(&self) -> usize {
        if self.compute_threads > 0 {
            self.compute_threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .max(1)
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct KafkaConfig {
    pub enabled: bool,
    pub brokers: String,
    pub topic: String,
    pub group_id_prefix: String,
    pub auto_offset_reset: String,
    pub replay_margin_ms: i64,
    pub catchup_timeout_ms: u64,
    pub catchup_max_lag: i64,
    pub properties: HashMap<String, String>,
}

impl Default for KafkaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            brokers: "127.0.0.1:9092".to_string(),
            topic: "ad_update".to_string(),
            group_id_prefix: "target_server".to_string(),
            auto_offset_reset: "earliest".to_string(),
            replay_margin_ms: 60_000,
            catchup_timeout_ms: 60_000,
            catchup_max_lag: 0,
            properties: HashMap::new(),
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct DagNodeConfig {
    pub name: String,
    pub op: String,
    #[serde(default)]
    pub deps: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct DagConfig {
    pub parallel_threshold: usize,
    pub chunk_size: usize,
    pub nodes: Vec<DagNodeConfig>,
}

impl Default for DagConfig {
    fn default() -> Self {
        Self {
            parallel_threshold: 128,
            chunk_size: 256,
            nodes: vec![
                DagNodeConfig {
                    name: "media_block".into(),
                    op: "media_block".into(),
                    deps: vec![],
                    enabled: true,
                },
                DagNodeConfig {
                    name: "creative_spec".into(),
                    op: "creative_spec".into(),
                    deps: vec![],
                    enabled: true,
                },
                DagNodeConfig {
                    name: "bid_floor".into(),
                    op: "bid_floor".into(),
                    deps: vec![],
                    enabled: true,
                },
                DagNodeConfig {
                    name: "dedup_cap".into(),
                    op: "dedup_cap".into(),
                    deps: vec!["media_block".into(), "creative_spec".into(), "bid_floor".into()],
                    enabled: true,
                },
                DagNodeConfig {
                    name: "bid_rank_truncate".into(),
                    op: "bid_rank_truncate".into(),
                    deps: vec!["dedup_cap".into()],
                    enabled: true,
                },
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DimSource {
    User,
    Request,
    #[default]
    Auto,
}

impl DimSource {
    pub fn as_str(self) -> &'static str {
        match self {
            DimSource::User => "user",
            DimSource::Request => "request",
            DimSource::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MissingPolicy {
    #[default]
    Strict,
    Pass,
}

impl MissingPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            MissingPolicy::Strict => "strict",
            MissingPolicy::Pass => "pass",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DimConfig {
    pub name: String,
    #[serde(default)]
    pub source: DimSource,
    #[serde(default)]
    pub missing: MissingPolicy,
}

impl DimConfig {
    pub fn default_for(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            source: DimSource::Auto,
            missing: MissingPolicy::Strict,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct DimRegistry {
    dims: HashMap<String, DimConfig>,
}

impl DimRegistry {
    pub fn from_configs(configs: &[DimConfig]) -> Self {
        let mut dims = HashMap::with_capacity(configs.len());
        for c in configs {
            dims.insert(c.name.clone(), c.clone());
        }
        Self { dims }
    }

    pub fn get_or_default(&self, name: &str) -> DimConfig {
        self.dims
            .get(name)
            .cloned()
            .unwrap_or_else(|| DimConfig::default_for(name))
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.dims.keys().map(String::as_str)
    }

    /// 校验配置中的所有维度名均属于 `Target` 表定义的字段。
    pub fn validate(&self) -> anyhow::Result<()> {
        let mut unknown: Vec<&str> = self
            .dims
            .keys()
            .map(String::as_str)
            .filter(|name| !is_target_dim(name))
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            bail!(
                "配置中包含未在 Target 表中定义的定向维度: {}",
                unknown.join(", ")
            );
        }
        Ok(())
    }
}

pub fn load(path: impl AsRef<Path>) -> anyhow::Result<ServerConfig> {
    let p = path.as_ref();
    let content =
        std::fs::read_to_string(p).with_context(|| format!("读取配置文件失败: {}", p.display()))?;
    let cfg: ServerConfig =
        toml::from_str(&content).with_context(|| format!("解析配置文件失败: {}", p.display()))?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dim_registry_validate() {
        let valid = DimRegistry::from_configs(&[
            DimConfig {
                name: "age".into(),
                source: DimSource::User,
                missing: MissingPolicy::Strict,
            },
            DimConfig {
                name: "weekday".into(),
                source: DimSource::Request,
                missing: MissingPolicy::Strict,
            },
        ]);
        assert!(valid.validate().is_ok());

        let invalid = DimRegistry::from_configs(&[
            DimConfig {
                name: "age".into(),
                source: DimSource::User,
                missing: MissingPolicy::Strict,
            },
            DimConfig {
                name: "foo_bar".into(),
                source: DimSource::Auto,
                missing: MissingPolicy::Strict,
            },
        ]);
        assert!(invalid.validate().is_err());
    }
}
