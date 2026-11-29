//! Times the writer alone: 1M vectors and a graph of degree 64, written
//! as a float, a byte and a binary index, and as the graph and ids alone.
//!
//! Each file goes to two sinks. One drops the bytes, which leaves the
//! writer's own work. The other copies them into parts of 16 MiB, each
//! newly allocated, as an upload takes them. Each time is the best of five.
//!
//! ```text
//! cargo run --release -p knn-write --example write_bench [DIMENSION]
//! ```
//!
//! The dimension is 768 unless given; it must be a multiple of 8. The run
//! holds about 5 bytes per vector component and 256 MB of graph.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a tool for the benchmark: failing loudly is the point"
)]
#![allow(
    clippy::cast_precision_loss,
    reason = "sizes and counts far below 2^52, shown to three digits"
)]

use std::io::{self, Write};
use std::time::Instant;

use knn_write::{IndexFile, IndexSpec, Metric, Vectors};

const VECTORS: usize = 1_000_000;
const DEGREE: usize = 64;
const PART: usize = 16 << 20;
const RUNS: usize = 5;

/// Counts the bytes and drops them.
struct Dropped(u64);

impl Write for Dropped {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0 += buf.len() as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Copies the bytes into parts, each allocated as the one before it is
/// dropped.
struct Parts {
    part: Vec<u8>,
    taken: u64,
}

impl Write for Parts {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let room = PART - self.part.len();
        let (taken, _) = buf.split_at(buf.len().min(room));
        self.part.extend_from_slice(taken);
        self.taken += taken.len() as u64;
        if self.part.len() == PART {
            self.part = Vec::with_capacity(PART);
        }
        Ok(taken.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The best of the runs' seconds, each run returning the bytes it took.
fn best(size: u64, mut run: impl FnMut() -> u64) -> f64 {
    (0..RUNS)
        .map(|_| {
            let start = Instant::now();
            assert_eq!(run(), size);
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let dimension: usize = std::env::args()
        .nth(1)
        .map_or(768, |arg| arg.parse().unwrap());
    assert!(dimension.is_multiple_of(8), "a multiple of 8, for the bits");
    let count = u64::try_from(VECTORS).unwrap();
    // Neighbors from a 64-bit linear congruential generator.
    let mut state = 1_u64;
    let graph: Vec<u32> = (0..VECTORS * DEGREE)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            u32::try_from((state >> 33) % count).unwrap()
        })
        .collect();
    let ids: Vec<i32> = (0..i32::try_from(VECTORS).unwrap()).collect();
    let values = VECTORS * dimension;
    let floats: Vec<f32> = (0..1000_u16).cycle().take(values).map(f32::from).collect();
    let int8s: Vec<i8> = (i8::MIN..=i8::MAX).cycle().take(values).collect();
    let bits: Vec<u8> = (0..=u8::MAX).cycle().take(values / 8).collect();
    let cases = [
        ("graph and ids alone", Vectors::F32(&[]), Metric::L2, true),
        ("float", Vectors::F32(&floats), Metric::L2, false),
        ("byte", Vectors::I8(&int8s), Metric::L2, false),
        ("binary", Vectors::Bits(&bits), Metric::Hamming, false),
    ];
    println!("{VECTORS} vectors, dimension {dimension}, degree {DEGREE}; best of {RUNS}");
    println!("| File | MiB | Dropped s | MiB/s | Into parts s | MiB/s |");
    println!("| --- | --- | --- | --- | --- | --- |");
    for (name, vectors, metric, skip) in cases {
        let file = IndexFile::new(IndexSpec {
            dimension,
            metric,
            graph: &graph,
            graph_degree: DEGREE,
            vectors,
            ids: &ids,
            ef_construction: 100,
            ef_search: 100,
            skip_stored_vectors: skip,
        })
        .unwrap();
        let size = file.size();
        let mib = size as f64 / f64::from(1_u32 << 20);
        let dropped = best(size, || {
            let mut sink = Dropped(0);
            file.write_to(&mut sink).unwrap();
            sink.0
        });
        let parts = best(size, || {
            let mut sink = Parts {
                part: Vec::with_capacity(PART),
                taken: 0,
            };
            file.write_to(&mut sink).unwrap();
            sink.taken
        });
        println!(
            "| {name} | {mib:.0} | {dropped:.3} | {:.0} | {parts:.3} | {:.0} |",
            mib / dropped,
            mib / parts,
        );
    }
}
