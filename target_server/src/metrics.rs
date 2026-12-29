use std::sync::atomic::AtomicU64;

#[derive(Debug, Default)]
pub struct Metrics {
    pub request_count: AtomicU64,
    pub candidate_in: AtomicU64,
    pub passed_out: AtomicU64,
    pub kafka_applied: AtomicU64,
    pub kafka_stale: AtomicU64,
    pub kafka_errors: AtomicU64,
    pub rebuild_count: AtomicU64,
    pub patch_count: AtomicU64,
    pub full_reload_count: AtomicU64,
}

impl Metrics {
    pub fn new() -> Self {
        Self::default()
    }
}
