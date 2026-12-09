//! One `Gpu` through builds of different dimensions in turn, as the service
//! keeps one for all its jobs. Needs the `gpu` feature, a CUDA GPU and the
//! conda environment in `environment.yml`.

// The clippy.toml test allowances cover `#[test]` functions, not the
// helpers beside them; in a test crate panicking is the failure mechanism
// everywhere.
#![allow(clippy::unwrap_used, clippy::panic, reason = "test crate")]

use knn_gpu::{BuildParams, Gpu, HostVectors, Metric};

/// Values in [-0.5, 0.5) from a fixed-seed xorshift generator.
fn random_vectors(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[expect(clippy::cast_precision_loss, reason = "a 24-bit value is exact in f32")]
            let value = (state >> 40) as f32;
            value / 16_777_216.0 - 0.5
        })
        .collect()
}

/// A dimension again after a smaller one, whose search lowers the shared
/// memory its kernel may take: the third build must set it again, not
/// launch with what the first one found.
#[test]
fn builds_a_dimension_again_after_a_smaller_one() {
    let mut gpu = Gpu::new().unwrap();
    for (dimension, columns) in [(128, 128), (8, 8), (128, 128)] {
        let values = random_vectors(10_000 * columns, 11);
        let params = BuildParams::new(10_000, dimension, 16, Metric::L2).unwrap();
        let graph = gpu
            .build(HostVectors::F32(&values), columns, &params)
            .unwrap_or_else(|error| panic!("dimension {dimension}: {error}"));
        assert_eq!(graph.degree(), 64, "dimension {dimension}");
        assert_eq!(graph.out_of_range(), 0, "dimension {dimension}");
    }
}
