//! Builds on the GPU: the graph's shape and quality on random vectors, in
//! every element type and both metrics, and the input checks. Needs the
//! `gpu` feature, a CUDA GPU and the conda environment in
//! `environment.yml`.

// The clippy.toml test allowances cover `#[test]` functions, not the
// helpers beside them; in a test crate panicking is the failure mechanism
// everywhere.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test crate"
)]

use std::sync::Mutex;

use knn_gpu::{
    BinaryParams, BuildParams, Dataset, Error, Gpu, Graph, HostVectors, Metric, SearchPlan, fp16,
    pruning_room, pruning_workspace,
};

/// Held through each test's build: cargo runs the tests on parallel
/// threads, and two builds at once can crash the process (see `Gpu`).
static GPU: Mutex<()> = Mutex::new(());

/// Builds on a `Gpu` of its own, one test at a time.
fn build(vectors: HostVectors<'_>, dimension: usize, params: &BuildParams) -> Result<Graph, Error> {
    // The callers check the result after the lock is released, so nothing
    // panics while it is held.
    let _gpu = GPU.lock().expect("a build panicked holding the GPU lock");
    let mut gpu = Gpu::new()?;
    gpu.build(vectors, dimension, params)
}

/// A binary build on a `Gpu` of its own, one test at a time.
fn build_binary(bits: &[u8], dimension: usize, params: BinaryParams) -> Result<Graph, Error> {
    let _gpu = GPU.lock().expect("a build panicked holding the GPU lock");
    let mut gpu = Gpu::new()?;
    gpu.build_binary(bits, dimension, &params)
}

/// Bytes from a fixed-seed xorshift generator.
fn random_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[7]
        })
        .collect()
}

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

fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::L2 => a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum(),
        Metric::InnerProduct => -a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>(),
    }
}

/// The vectors' element type.
#[derive(Clone, Copy)]
enum Kind {
    F32,
    F16,
    I8,
}

/// Builds and checks: n x degree, every id in range and not the node
/// itself, and, over a sample of nodes, the nearest neighbor in most rows.
fn check(metric: Metric, kind: Kind) {
    const ROWS: usize = 5_000;
    const DIM: usize = 32;
    const SAMPLE: usize = 500;
    let mut values = random_vectors(ROWS * DIM, 0x9E37_79B9_7F4A_7C15);
    let f16s: Vec<u16> = values.iter().map(|&x| fp16::f32_to_f16(x)).collect();
    // Scaled to -127..=127; the nearest neighbors are then found among
    // these whole values, as the build sees them.
    #[expect(clippy::cast_possible_truncation, reason = "within -127..=127")]
    let i8s: Vec<i8> = values.iter().map(|&x| (x * 254.0).round() as i8).collect();
    let vectors = match kind {
        Kind::F32 => HostVectors::F32(&values),
        Kind::F16 => HostVectors::F16(&f16s),
        Kind::I8 => HostVectors::I8(&i8s),
    };
    let params = BuildParams::new(5_000, 32, 16, metric).unwrap();
    let graph = build(vectors, DIM, &params).unwrap();
    if let Kind::I8 = kind {
        values = i8s.iter().map(|&x| f32::from(x)).collect();
    }

    let degree = params.graph_degree as usize;
    assert_eq!(graph.degree(), degree);
    assert_eq!(graph.neighbors().len(), ROWS * degree);
    assert_eq!(graph.out_of_range(), 0);

    let row = |i: usize| &values[i * DIM..(i + 1) * DIM];
    for (node, neighbors) in graph.neighbors().chunks_exact(degree).enumerate() {
        assert!(
            neighbors.iter().all(|&n| n as usize != node),
            "node {node} lists itself"
        );
    }
    let mut found = 0;
    for node in (0..ROWS).step_by(ROWS / SAMPLE) {
        let neighbors = &graph.neighbors()[node * degree..(node + 1) * degree];
        let nearest = (0..ROWS)
            .filter(|&other| other != node)
            .min_by(|&a, &b| {
                distance(metric, row(node), row(a)).total_cmp(&distance(metric, row(node), row(b)))
            })
            .unwrap();
        found += usize::from(neighbors.contains(&u32::try_from(nearest).unwrap()));
    }
    // A sanity bound, not a quality bar: a random graph of degree 64 holds
    // the nearest in about 1.3% of rows, while the service's settings (all
    // 70 lists probed, but 8 PQ subspaces and no refinement) leave it out of
    // some. Parity with the service is measured against its baseline
    // (`examples/build_inputs.rs`), not here.
    assert!(
        found * 2 >= SAMPLE,
        "{found} of {SAMPLE} sampled rows hold the nearest"
    );
}

#[test]
fn builds_l2_float32() {
    check(Metric::L2, Kind::F32);
}

#[test]
fn builds_inner_product_float32() {
    check(Metric::InnerProduct, Kind::F32);
}

#[test]
fn builds_l2_float16() {
    check(Metric::L2, Kind::F16);
}

#[test]
fn builds_l2_int8() {
    check(Metric::L2, Kind::I8);
}

/// Small segments of random unit vectors under inner product: 5 of their
/// lists can hold fewer vectors than a row needs, and cuVS then refuses the
/// graph.
#[test]
fn builds_small_inner_product_segments() {
    const DIM: usize = 64;
    for (doc_count, rows) in [(150, 150), (500, 500), (1_000, 1_000), (2_000, 2_000)] {
        let mut values = random_vectors(rows * DIM, 0x9E37_79B9_7F4A_7C15);
        for row in values.as_chunks_mut::<DIM>().0 {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in row {
                *x /= norm;
            }
        }
        let params = BuildParams::new(doc_count, 64, 16, Metric::InnerProduct).unwrap();
        let graph = build(HostVectors::F32(&values), DIM, &params)
            .unwrap_or_else(|error| panic!("{doc_count} vectors: {error}"));
        assert_eq!(graph.degree(), 64, "{doc_count} vectors");
        assert_eq!(graph.out_of_range(), 0, "{doc_count} vectors");
    }
}

#[test]
fn adds_room_to_a_workspace_the_search_would_not_fit() {
    // In a small enough workspace, the search of 20,000 vectors of 768 at
    // m 32 takes more than cuVS plans by: its lookup tables, where the
    // cores keep them in device memory, and its selection's buffers. The
    // build adds the room its plan finds, or cuVS would fail it.
    builds_with_no_room_to_spare(20_000, &[768], 32, Binds::Search);
}

#[test]
fn adds_room_for_a_radix_selection() {
    // At m 64 the search keeps 257 candidates, more than a warp sort
    // selects. Of 33,000 vectors of 512, in chunks small enough for the
    // room, RAFT's radix selection can run several blocks a row, and then
    // keeps counts and counters for each row besides its buffers: on the
    // RTX 4070 it does. Where the pruning after the search takes more at
    // 512 dimensions, as on an A100, H100 or B200, the search of more
    // dimensions sets the room. The plan selects by radix at every one of
    // them, its 257 candidates the same; but at 1,024 dimensions on the
    // 4070 a build passed with the radix's counters miscounted, so 512
    // comes first.
    builds_with_no_room_to_spare(33_000, &[512, 768, 1_024], 64, Binds::Search);
}

#[test]
fn adds_room_for_the_pruning() {
    // cuVS prunes the graph 262,144 vectors at a time, prefetching the
    // next batch: 270,000 vectors at m 16 take 135 MB of the workspace
    // there, where the search of 8 dimensions takes far less.
    builds_with_no_room_to_spare(270_000, &[8], 16, Binds::Pruning);
}

#[test]
fn adds_room_for_a_binary_build_s_pruning() {
    // The same pruning after an NN-descent build: in a workspace that the
    // room brings to what it takes, to the byte, the build succeeds.
    const BITS: u32 = 256;
    let rows = 270_000_u32;
    let params = BinaryParams::new(rows, BITS, 16).unwrap();
    let taken = pruning_workspace(rows, params.graph_degree);
    let workspace = taken - 66 * MIB;
    assert_eq!(pruning_room(rows, params.graph_degree, workspace), 66 * MIB);
    let bits = random_bytes(rows as usize * BITS as usize / 8, 0x2545_F491_4F6C_DD1D);
    let graph = {
        let _gpu = GPU.lock().expect("a build panicked holding the GPU lock");
        Gpu::with_workspace(workspace)
            .and_then(|mut gpu| gpu.build_binary(&bits, BITS as usize, &params))
    };
    let graph = graph.unwrap();
    assert_eq!(graph.degree(), params.graph_degree as usize);
    assert_eq!(graph.out_of_range(), 0);
}

const MIB: u64 = 1 << 20;

/// The stage of a build that a test holds the plan's room to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Binds {
    /// The IVF-PQ search that seeds the graph.
    Search,
    /// The pruning of the graph after it.
    Pruning,
}

/// A workspace whose build needs room past it.
#[derive(Debug, Clone, Copy)]
struct Short {
    workspace: u64,
    /// The stage asked for takes the workspace and its room to the byte.
    exact: bool,
}

/// Walks from 64 MiB down, at most 64 steps, for a workspace whose room
/// the build uses to the byte, and in the stage `binds`, given a plan's
/// room and what it takes of the workspace with it (`plan`) and what the
/// pruning takes (`pruning`). The room is in whole MiB, so of the
/// workspaces up to a MiB smaller, the bisection finds one where the room
/// stays the same and the least of it is left: where a byte less adds a
/// MiB, usually all of it. Where the batching changes there instead, or
/// the other stage takes the most, the walk goes on below. The first
/// workspace found stands in where none is exact; `None` where no
/// workspace walked gets room.
fn short_workspace(
    plan: impl Fn(u64) -> Option<(u64, u64)>,
    pruning: u64,
    binds: Binds,
) -> Option<Short> {
    let room = |workspace| plan(workspace).map(|(room, _)| room);
    let mut near = None;
    let mut workspace = 64 * MIB;
    for _ in 0..64 {
        if workspace <= MIB {
            break;
        }
        let Some(added) = room(workspace).filter(|&added| added > 0) else {
            workspace -= MIB;
            continue;
        };
        let (mut over, mut fits) = (workspace - MIB, workspace);
        while fits - over > 1 {
            let middle = over + (fits - over) / 2;
            if room(middle) == Some(added) {
                fits = middle;
            } else {
                over = middle;
            }
        }
        let exact = plan(fits).is_some_and(|(added, taken)| {
            let stage = match binds {
                Binds::Search => taken > pruning,
                Binds::Pruning => taken == pruning,
            };
            stage && taken == fits + added
        });
        if exact {
            return Some(Short {
                workspace: fits,
                exact,
            });
        }
        near.get_or_insert(Short {
            workspace: fits,
            exact,
        });
        workspace = fits - 1;
    }
    near
}

/// Builds `rows` vectors at `m` in a workspace too small for them, one
/// whose room the stage `binds` uses to the byte ([`short_workspace`]),
/// of the first of `dimensions` that has one on this GPU: the plan counts
/// every byte that stage takes of it, or cuVS, held to the workspace and
/// the room, fails the build.
fn builds_with_no_room_to_spare(rows: u32, dimensions: &[u32], m: u32, binds: Binds) {
    let built = {
        let _gpu = GPU.lock().expect("a build panicked holding the GPU lock");
        Gpu::new().map(|gpu| gpu.cores()).and_then(|cores| {
            let planned = dimensions.iter().map(|&dimension| {
                let params = BuildParams::new(rows, dimension, m, Metric::L2).unwrap();
                let dataset = Dataset {
                    rows,
                    dimension,
                    value_bytes: 4,
                };
                let pruning = pruning_workspace(rows, params.graph_degree);
                let short = short_workspace(
                    |workspace| {
                        SearchPlan::new(&cores, &params, dataset, workspace)
                            .map(|plan| (plan.added_workspace, plan.taken))
                    },
                    pruning,
                    binds,
                );
                (dimension, params, short)
            });
            let mut chosen = None;
            for plan in planned {
                let exact = plan.2.is_some_and(|short| short.exact);
                chosen = Some(plan);
                if exact {
                    break;
                }
            }
            let (dimension, params, short) = chosen.expect("a dimension to build");
            // None exact fails below, without a build to wait for.
            let Some(workspace) = short
                .filter(|short| short.exact)
                .map(|short| short.workspace)
            else {
                return Ok((None, params, short, cores));
            };
            let values = random_vectors(rows as usize * dimension as usize, 0x2545_F491_4F6C_DD1D);
            let mut gpu = Gpu::with_workspace(workspace)?;
            let graph = gpu.build(HostVectors::F32(&values), dimension as usize, &params)?;
            Ok((Some(graph), params, short, cores))
        })
    };
    let (graph, params, short, cores) = built.unwrap();
    // Every GPU the plan knows has such a workspace for one of these
    // dimensions; were none left, these tests would hold the plan to less
    // without saying so.
    assert!(
        short.is_some_and(|short| short.exact),
        "{short:?} on {cores:?}"
    );
    let graph = graph.expect("a build at the exact workspace");
    let degree = params.graph_degree as usize;
    assert_eq!(graph.neighbors().len(), rows as usize * degree);
    assert_eq!(graph.out_of_range(), 0);
}

#[test]
fn builds_inner_product_int8() {
    check(Metric::InnerProduct, Kind::I8);
}

/// The graph of random binary vectors: n x degree, every id in range and
/// not the node itself, and, over a sample, the nearest in Hamming distance
/// in most rows.
#[test]
fn builds_binary_vectors_in_hamming_distance() {
    const ROWS: usize = 5_000;
    const BITS: usize = 256;
    const SAMPLE: usize = 500;
    let bits = random_bytes(ROWS * BITS / 8, 0x2545_F491_4F6C_DD1D);
    let params = BinaryParams::new(5_000, 256, 16).unwrap();
    let graph = build_binary(&bits, BITS, params).unwrap();
    let degree = params.graph_degree as usize;
    assert_eq!(graph.degree(), degree);
    assert_eq!(graph.neighbors().len(), ROWS * degree);
    assert_eq!(graph.out_of_range(), 0);
    let row = |i: usize| &bits[i * BITS / 8..(i + 1) * BITS / 8];
    let hamming =
        |a: &[u8], b: &[u8]| -> u32 { a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum() };
    let mut found = 0;
    for (node, neighbors) in graph.neighbors().chunks_exact(degree).enumerate() {
        assert!(
            neighbors.iter().all(|&n| n as usize != node),
            "node {node} lists itself"
        );
        if node % (ROWS / SAMPLE) != 0 {
            continue;
        }
        let nearest = (0..ROWS)
            .filter(|&other| other != node)
            .min_by_key(|&other| hamming(row(node), row(other)))
            .unwrap();
        // Ties are common in Hamming distance: any vector as near counts.
        let best = hamming(row(node), row(nearest));
        found += usize::from(
            neighbors
                .iter()
                .any(|&n| hamming(row(node), row(n as usize)) == best),
        );
    }
    assert!(
        found * 2 >= SAMPLE,
        "{found} of {SAMPLE} sampled rows hold a nearest"
    );
}

/// With fewer vectors than the degree asked for, cuVS lowers the degree
/// to their count less one, as it did for the upstream service's builds of
/// 40 vectors at m 16.
#[test]
fn takes_the_degree_cuvs_lowers_for_few_binary_vectors() {
    let bits = random_bytes(40 * 32, 7);
    let params = BinaryParams::new(40, 256, 16).unwrap();
    let graph = build_binary(&bits, 256, params).unwrap();
    assert_eq!(graph.degree(), 39);
    assert_eq!(graph.neighbors().len(), 40 * 39);
    assert_eq!(graph.out_of_range(), 0);
    // A degree far past the vectors takes no more host memory: cuVS lowers
    // it the same way.
    let wide = BinaryParams {
        graph_degree: u32::MAX,
    };
    let graph = build_binary(&bits, 256, wide).unwrap();
    assert_eq!(graph.degree(), 39);
}

#[test]
fn refuses_binary_partial_rows() {
    let bits = random_bytes(100, 1);
    let params = BinaryParams::new(10, 80, 16).unwrap();
    assert_eq!(
        build_binary(&bits[..99], 80, params),
        Err(Error::Vectors {
            values: 99,
            dimension: 80
        })
    );
    assert_eq!(
        build_binary(&bits, 12, params),
        Err(Error::Bits { dimension: 12 })
    );
}

/// `BinaryParams::new` refuses an m of 0; a degree of 0 set directly is
/// the shim's to refuse, naming the entry point.
#[test]
fn refuses_a_binary_degree_of_zero() {
    let bits = random_bytes(100, 1);
    let params = BinaryParams { graph_degree: 0 };
    match build_binary(&bits, 80, params) {
        Err(Error::Cuvs { call, message }) => {
            assert_eq!(call, "knn_cagra_build_binary");
            assert!(message.contains("graph degree 0"), "{message}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn refuses_partial_rows() {
    let values = random_vectors(100, 1);
    let params = BuildParams::new(10, 10, 16, Metric::L2).unwrap();
    assert_eq!(
        build(HostVectors::F32(&values[..99]), 10, &params),
        Err(Error::Vectors {
            values: 99,
            dimension: 10
        })
    );
}
