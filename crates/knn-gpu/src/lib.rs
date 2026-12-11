//! Builds CAGRA graphs on the GPU through cuVS, with the parameter rules
//! of the upstream remote-vector-index-builder, and owns the per-GPU
//! resources the builds share.
//!
//! [`BuildParams`] and [`BinaryParams`] (the service's rules), [`Cores`]
//! (what a GPU's cores decide of a build) and [`fp16`] (the service's fp32
//! to fp16 conversion) build anywhere. The build itself, `Gpu`, is behind
//! the `gpu` feature, which needs Linux, a C++20 compiler and the conda
//! environment in `environment.yml`; it is named, not linked, here, since
//! without the feature it does not exist.

mod cores;
mod error;
pub mod fp16;
#[cfg(feature = "gpu")]
#[expect(
    unsafe_code,
    reason = "the FFI with the C++ shim over cuVS; every block carries a SAFETY comment"
)]
mod gpu;
mod ivf_pq;
mod params;
mod search;

pub use cores::{Capability, Cores, Kernel};
pub use error::Error;
#[cfg(feature = "gpu")]
pub use gpu::{DeviceMemory, Gpu, Graph, HostVectors, Reservation, device_memory};
pub use ivf_pq::{ivf_pq_batch_rows, ivf_pq_build_bytes, ivf_pq_index_bytes};
pub use params::{BinaryParams, BuildParams, Metric};
pub use search::{Dataset, SearchChunk, SearchPlan, pruning_room, pruning_workspace};
