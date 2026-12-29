pub mod pb {
    pub mod model {
        tonic::include_proto!("target.model");
    }
    pub mod service {
        tonic::include_proto!("target.service");
    }
}

pub mod config;
pub mod dag;
pub mod double_buffer;
pub mod filter;
pub mod forward;
pub mod inverted;
pub mod metrics;
pub mod reloader;
pub mod service;
pub mod sharded_index;
pub mod snapshot;
pub mod target_fields;
pub mod updater;

#[cfg(feature = "kafka")]
pub mod kafka;
