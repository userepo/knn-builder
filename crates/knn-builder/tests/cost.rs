//! The cost model against what it was fitted from: every build of the grid
//! (`fixtures/grid/runs.json`, and `m-runs.json` for the build's seconds)
//! costs what `tools/grid/fit.py`'s models in `fixtures/grid/fits.json`
//! say, so the constants are the fit's, and a refit that changes them fails
//! here until the model follows. And against what it was not fitted to,
//! byte builds (`fixtures/grid/byte-runs.json`, `byte-cpu.json`), predicted
//! within the errors of the builds it was. The binary models are held to
//! `binary-fits.json` on every binary build alike (`binary-runs.json`,
//! `binary-m-runs.json`, `binary-cpu.json`), and those of the builds that
//! probe every IVF-PQ list, of at most 50,000 vectors, to `small-fits.json`
//! (`small-runs.json`, `small-m-runs.json`). A build's device peak is, as
//! fit.py takes it, the larger of its 5 ms sample and its reading in
//! `tight.json` or `small-tight.json`, where it has one. `first.json` holds
//! what the grids leave out: each build as its process's first; and
//! `wide-runs.json` builds past their dimensions, to 16,000.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test crate"
)]

use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

use knn_builder::cost::{CpuThreads, DEVICE_MARGIN, DEVICE_MARGIN_LEAST, Fitted, Stages};
use knn_builder::{DataType, GraphParams, Job, RecallCheck, SpaceType};
use knn_gpu::{
    BuildParams, Capability, Cores, Dataset, SearchPlan, ivf_pq_build_bytes, ivf_pq_index_bytes,
    pruning_workspace,
};
use serde_json::Value;

/// The RTX 4070 Laptop GPU, which the grid ran on, with the most workspace
/// a build plans by.
const RTX_4070: Fitted = Fitted {
    cores: Cores::RTX_4070_LAPTOP,
    workspace: SearchPlan::MOST_WORKSPACE,
    projection_threads: NonZeroUsize::MIN.saturating_add(7),
};

/// The RTX 4070's own workspace: a quarter of the 8,585,216,000 bytes CUDA
/// reports of it.
const LAPTOP_WORKSPACE: u64 = 8_585_216_000 / 4;

fn fixture(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/grid")
        .join(name);
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// The grid's completed builds, the warm-up ones left out as fit.py
/// leaves them.
fn builds() -> Vec<Value> {
    completed("runs.json")
}

/// The completed builds of a grid's runs, the warm-up ones, of 10,000
/// vectors, left out.
fn completed(name: &str) -> Vec<Value> {
    let Value::Array(runs) = fixture(name) else {
        panic!("{name} is a list")
    };
    runs.into_iter()
        .filter(|r| r["task_status"] == "COMPLETED_INDEX_BUILD")
        .filter(|r| r["shape"]["doc_count"] != 10_000)
        .collect()
}

/// A build's device peak: the larger of its 5 ms sample and its reading
/// in `tight.json`, which the briefest builds need.
fn peak(record: &Value) -> f64 {
    peak_with(record, "tight.json")
}

/// The forecast of `job`'s device peak on the 4070 with the margin alone:
/// [`DEVICE_MARGIN`], at least [`DEVICE_MARGIN_LEAST`].
fn with_margin(job: &Job) -> f64 {
    let forecast = RTX_4070.device_peak_bytes(job);
    (forecast * (1.0 + DEVICE_MARGIN)).max(forecast + DEVICE_MARGIN_LEAST)
}

/// [`peak`], the readings taken from `name`.
fn peak_with(record: &Value, name: &str) -> f64 {
    let Value::Array(tight) = fixture(name) else {
        panic!("{name} is a list")
    };
    let sampled = record["device"]["peak_bytes"].as_f64().unwrap();
    tight
        .iter()
        .find(|t| t["input"] == record["input"] && t["m"] == record["shape"]["m"])
        .map_or(sampled, |t| sampled.max(t["peak_bytes"].as_f64().unwrap()))
}

fn job(record: &Value) -> Job {
    let shape = &record["shape"];
    let number = |key: &str| u32::try_from(shape[key].as_u64().unwrap()).unwrap();
    Job {
        bucket: "grid".into(),
        vector_path: "a/vectors.knnvec".into(),
        doc_id_path: "a/doc_ids.knndid".into(),
        dimension: number("dimension"),
        doc_count: number("doc_count"),
        data_type: match shape["data_type"].as_str().unwrap() {
            "float" => DataType::Float,
            "half_float" => DataType::HalfFloat,
            "byte" => DataType::Byte,
            "binary" => DataType::Binary,
            other => panic!("{other}"),
        },
        // Only the grid of small builds has inputs of another metric.
        space_type: match record["input"].as_str() {
            Some(name) if name.starts_with("ip-") => SpaceType::InnerProduct,
            _ => SpaceType::L2,
        },
        m: number("m"),
        ef_construction: 100,
        ef_search: 100,
        skip_stored_vectors: false,
        project_link_to_base_layer: false,
        recall_check: RecallCheck::default(),
    }
}

/// A model of fits.json, evaluated on `terms` as fit.py names them.
fn evaluate(model: &Value, terms: &[(&str, f64)]) -> f64 {
    let model = model.as_object().unwrap();
    for name in model.keys() {
        assert!(
            terms.iter().any(|(t, _)| t == name),
            "fit.py's term {name} is not modeled"
        );
    }
    terms
        .iter()
        .map(|(name, value)| model.get(*name).map_or(0.0, |c| c.as_f64().unwrap()) * value)
        .sum()
}

/// `value` bytes as the models count them.
fn bytes(value: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "bytes of a few GB, exact in f64"
    )]
    let bytes = value as f64;
    bytes
}

fn close(rust: f64, fit: f64, what: &str, record: &Value) {
    assert!(
        (rust - fit).abs() <= 1e-9 * fit.abs().max(1.0),
        "{what} of {}: {rust} here, {fit} in fits.json",
        record["shape"]
    );
}

#[test]
fn costs_what_the_fit_says() {
    let fits = fixture("fits.json");
    let builds = builds();
    assert_eq!(builds.len(), 58);
    for record in &builds {
        let job = job(record);
        let shape = &record["shape"];
        let n = shape["doc_count"].as_f64().unwrap();
        let d = shape["dimension"].as_f64().unwrap();
        let fp32 = shape["blob_dtype"] == "<f4";
        let s = if fp32 { 4.0 } else { 2.0 };
        let g = degree(&job);
        let stages = RTX_4070.stages(&job);
        close(
            stages.build,
            build_seconds(&fits, record),
            "build seconds",
            record,
        );
        let upload = evaluate(
            &fits["upload_seconds"]["terms"],
            &[("1", 1.0), ("n d s", n * d * s), ("n g", n * g), ("n", n)],
        );
        close(stages.upload, upload, "upload seconds", record);
        // The model counts a half_float blob as fp32 until its size is
        // read; the grid's fp16 blobs were fp16.
        if fp32 {
            let download = evaluate(
                &fits["download_seconds"]["terms"],
                &[("1", 1.0), ("n d s", n * d * s), ("n", n)],
            );
            close(stages.download, download, "download seconds", record);
        }
        let file = evaluate(
            &fits["file_bytes"]["terms"],
            &[("1", 1.0), ("n d s", n * d * s), ("n g", n * g), ("n", n)],
        );
        close(Fitted::file_bytes(&job), file, "file bytes", record);
        let device = &fits["device_peak_bytes"];
        let rows = device["rows"].as_f64().unwrap();
        // What cuVS allocates, in the workspace fit.py plans by.
        let (params, dataset) = ivf_pq_inputs(&job);
        let ivf_pq = bytes(ivf_pq_build_bytes(&params, dataset, RTX_4070.workspace))
            + evaluate(
                &device["ivf_pq_phase"],
                &[("1", 1.0), ("d", d), ("n d", n * d)],
            );
        let graph = (4.0 * n * g
            + evaluate(
                &device["graph_phase"],
                &[
                    ("1", 1.0),
                    ("n g", n * g),
                    ("min(n, rows) g", n.min(rows) * g),
                ],
            ))
        .max(4.0 * n * g + pruned(n, g));
        close(
            RTX_4070.device_peak_bytes(&job),
            ivf_pq.max(graph),
            "device peak",
            record,
        );
    }
    // And so misses the peaks as fit.py says, which counts what cuVS
    // allocates as knn-gpu does.
    for (errors_of, held_out) in [("train", false), ("held_out", true)] {
        let errors = Errors::of(
            builds
                .iter()
                .filter(|r| {
                    let n = r["shape"]["doc_count"].as_u64().unwrap();
                    [250_000, 750_000].contains(&n) == held_out
                })
                .map(|r| (RTX_4070.device_peak_bytes(&job(r)), peak(r))),
        );
        let fitted = Errors::at(&fits["device_peak_bytes"][errors_of]);
        assert!(
            errors.rounds_to(&fitted),
            "{errors_of}: {errors:?}, {fitted:?}"
        );
    }
}

/// The parameters and dataset of `job`'s IVF-PQ build.
fn ivf_pq_inputs(job: &Job) -> (BuildParams, Dataset) {
    let Ok(GraphParams::IvfPq(params)) = job.graph_params() else {
        panic!("{} vectors build over IVF-PQ", job.doc_count)
    };
    let value_bytes = match job.data_type {
        DataType::Float => 4,
        DataType::HalfFloat => 2,
        _ => 1,
    };
    let dataset = Dataset {
        rows: job.doc_count,
        dimension: job.dimension,
        value_bytes,
    };
    (params, dataset)
}

/// The builds at m 64 to 192 (`m-runs.json`), of wider graphs than the
/// grid's, cost the seconds `fits.json` says, which were fitted to them as
/// well: the model's errors are those fit.py reports.
#[test]
fn costs_what_the_fit_says_at_wider_graphs() {
    let fits = fixture("fits.json");
    let wider = completed("m-runs.json");
    assert_eq!(wider.len(), 8);
    for record in &wider {
        let build = RTX_4070.stages(&job(record)).build;
        close(build, build_seconds(&fits, record), "build seconds", record);
    }
    let all: Vec<Value> = builds().into_iter().chain(wider).collect();
    for (errors_of, held_out) in [("train", false), ("held_out", true)] {
        let errors = Errors::of(
            all.iter()
                .filter(|r| {
                    let n = r["shape"]["doc_count"].as_u64().unwrap();
                    [250_000, 750_000].contains(&n) == held_out
                })
                .map(|r| {
                    let observed = r["seconds"]["build"].as_f64().unwrap();
                    (RTX_4070.stages(&job(r)).build, observed)
                }),
        );
        let fitted = Errors::at(&fits["build_seconds"][errors_of]);
        assert!(
            errors.rounds_to(&fitted),
            "{errors_of}: {errors:?}, {fitted:?}"
        );
    }
}

/// A build's seconds by `fits.json`, its terms as fit.py's `TERMS` takes
/// them: the grids' float and fp16 builds.
fn build_seconds(fits: &Value, record: &Value) -> f64 {
    let job = job(record);
    let n = f64::from(job.doc_count);
    let d = f64::from(job.dimension);
    let s = if record["shape"]["blob_dtype"] == "<f4" {
        4.0
    } else {
        2.0
    };
    let g = degree(&job);
    // fit.py's gate: the measured case.
    let slow = if job.dimension == 768 && job.m == 32 {
        n.powf(1.5) * d
    } else {
        0.0
    };
    evaluate(
        &fits["build_seconds"]["terms"],
        &[
            ("1", 1.0),
            ("n d s", n * d * s),
            ("n^1.5 d", n.powf(1.5) * d),
            ("n g^2", n * g * g),
            ("n^1.5 d, slow search", slow),
            ("n max((g/256)^4 - 1, 0)", wide(n, g)),
        ],
    )
}

/// What cuVS's pruning of a graph of `n` vectors to `g` neighbors takes,
/// as fit.py and knn-gpu count it.
fn pruned(n: f64, g: f64) -> f64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "counts of the grid's builds, whole and far below u32::MAX"
    )]
    let (n, g) = (n as u32, g as u32);
    bytes(pruning_workspace(n, g))
}

/// The graph degree of a job built over IVF-PQ: m x 4, as the service
/// lowers it where the vectors are few.
fn degree(job: &Job) -> f64 {
    let Ok(GraphParams::IvfPq(params)) = job.graph_params() else {
        panic!("{} vectors build over IVF-PQ", job.doc_count)
    };
    f64::from(params.graph_degree)
}

/// fit.py's term of a build's seconds past degree 256.
fn wide(n: f64, g: f64) -> f64 {
    n * ((g / 256.0).powi(4) - 1.0).max(0.0)
}

/// The builds of at most 50,000 vectors, which probe every IVF-PQ list,
/// take the device memory `small-fits.json` says: at its peak the larger of
/// the search and the two phases of `fits.json`. The search is planned as
/// knn-gpu plans it, which fit.py ports.
#[test]
fn costs_what_the_small_fit_says() {
    let fits = fixture("small-fits.json");
    let phases = &fixture("fits.json")["device_peak_bytes"];
    let builds = completed("small-runs.json");
    assert_eq!(builds.len(), 54);
    let mut searches = 0;
    for record in &builds {
        let job = job(record);
        let shape = &record["shape"];
        let n = shape["doc_count"].as_f64().unwrap();
        let d = shape["dimension"].as_f64().unwrap();
        let g = degree(&job);
        let p = n.sqrt().floor();
        let (params, dataset) = ivf_pq_inputs(&job);
        let plan = SearchPlan::new(&RTX_4070.cores, &params, dataset, RTX_4070.workspace).unwrap();
        // The IVF-PQ build batches in the workspace with the search's room.
        let workspace = RTX_4070.workspace + plan.added_workspace;
        let ivf_pq = bytes(ivf_pq_build_bytes(&params, dataset, workspace))
            + evaluate(
                &phases["ivf_pq_phase"],
                &[("1", 1.0), ("d", d), ("n d", n * d)],
            );
        let graph = (4.0 * n * g
            + evaluate(
                &phases["graph_phase"],
                &[("1", 1.0), ("n g", n * g), ("min(n, rows) g", n * g)],
            ))
        .max(4.0 * n * g + pruned(n, g));
        // The index, the most the plan takes, and the terms of the chunk
        // of the most queries.
        let largest = plan.chunks.iter().max_by_key(|c| c.queries).unwrap();
        let search = bytes(ivf_pq_index_bytes(&params, dataset))
            + bytes(plan.expected)
            + bytes(plan.outside_workspace)
            + evaluate(
                &fits["device_peak_bytes"]["search_phase"],
                &[
                    ("1", 1.0),
                    ("d", d),
                    ("queries", f64::from(largest.queries)),
                    ("queries lists", f64::from(largest.queries) * p),
                    ("rows k", f64::from(plan.rows) * f64::from(plan.candidates)),
                    ("unfused", if largest.kernel.fused { 0.0 } else { 1.0 }),
                ],
            );
        close(
            RTX_4070.device_peak_bytes(&job),
            ivf_pq.max(graph).max(search),
            "device peak",
            record,
        );
        searches += usize::from(search > ivf_pq.max(graph));
    }
    // The search is the peak of some builds, and of some it is not.
    assert!((1..builds.len()).contains(&searches), "{searches}");
}

/// The small device model's errors are those fit.py reports: on the builds
/// it was fitted to, on the builds of 35,000 vectors it left out, and on
/// `small-m.json`'s builds at other m.
#[test]
fn misses_the_small_builds_peaks_as_fit_py_says() {
    let device = &fixture("small-fits.json")["device_peak_bytes"];
    let builds = completed("small-runs.json");
    let Value::Array(other_m) = fixture("small-m.json") else {
        panic!("small-m.json is a list")
    };
    // As fit.py splits them: the builds of 35,000 vectors are left out, at
    // m 16 and 32 and at other m, and the other builds at other m are
    // scored apart.
    let small = |held_out: bool| {
        builds
            .iter()
            .filter(move |r| (r["shape"]["doc_count"] == 35_000) == held_out)
            .map(|r| {
                (
                    RTX_4070.device_peak_bytes(&job(r)),
                    peak_with(r, "small-tight.json"),
                )
            })
    };
    let at_other_m = |held_out: bool| {
        other_m
            .iter()
            .filter(move |r| (first_job(r).doc_count == 35_000) == held_out)
            .map(|r| {
                (
                    RTX_4070.device_peak_bytes(&first_job(r)),
                    r["peak_bytes"].as_f64().unwrap(),
                )
            })
    };
    for (errors_of, errors) in [
        ("train", Errors::of(small(false))),
        ("held_out", Errors::of(small(true).chain(at_other_m(true)))),
        ("other_m", Errors::of(at_other_m(false))),
    ] {
        let fitted = Errors::at(&device[errors_of]);
        assert!(
            errors.rounds_to(&fitted),
            "{errors_of}: {errors:?}, {fitted:?}"
        );
    }
}

/// The builds of at most 50,000 vectors take the seconds `small-fits.json`
/// says, at m 16 and 32 (`small-runs.json`) and at m 4 to 256, six of those
/// inputs (`small-m-runs.json`): the model's errors are those fit.py
/// reports.
#[test]
fn takes_the_seconds_the_small_fit_says() {
    let fits = fixture("small-fits.json");
    let other_m = completed("small-m-runs.json");
    assert_eq!(other_m.len(), 72);
    let all: Vec<Value> = completed("small-runs.json")
        .into_iter()
        .chain(other_m)
        .collect();
    for record in &all {
        let job = job(record);
        let build = RTX_4070.stages(&job).build;
        close(
            build,
            small_build_seconds(&fits, &job),
            "build seconds",
            record,
        );
    }
    for (errors_of, held_out) in [("train", false), ("held_out", true)] {
        let errors = Errors::of(
            all.iter()
                .filter(|r| (r["shape"]["doc_count"] == 35_000) == held_out)
                .map(|r| {
                    let observed = r["seconds"]["build"].as_f64().unwrap();
                    (RTX_4070.stages(&job(r)).build, observed)
                }),
        );
        let fitted = Errors::at(&fits["build_seconds"][errors_of]);
        assert!(
            errors.rounds_to(&fitted),
            "{errors_of}: {errors:?}, {fitted:?}"
        );
    }
}

/// A build's seconds by `small-fits.json`, its terms as fit.py's
/// `small_terms` takes them.
fn small_build_seconds(fits: &Value, job: &Job) -> f64 {
    let n = f64::from(job.doc_count);
    let d = f64::from(job.dimension);
    let g = degree(job);
    let p = n.sqrt().floor();
    let when = |gate: bool| if gate { 1.0 } else { 0.0 };
    // At most the 128 candidates the fused kernel keeps.
    let fused = g < 128.0;
    let slow = when(small_slow_search(job));
    evaluate(
        &fits["build_seconds"]["terms"],
        &[
            ("1", 1.0),
            ("d", d),
            ("d, few", when(job.doc_count < 2_700) * d),
            ("n p d", n * p * d),
            ("n^2", n * n),
            ("n p g", n * p * g),
            ("n p d, fused", when(fused) * n * p * d),
            ("n p d, slow search", slow * n * p * d),
            ("n^2 d, slow search", slow * n * n * d),
            ("n max((g/256)^4 - 1, 0)", wide(n, g)),
        ],
    )
}

/// fit.py's `slow_small`, its gate of the slow search on the small builds'
/// shapes: more candidates than the fused kernel keeps, and a lookup table
/// of 260 bytes a dimension past a block's 101,376 bytes of shared memory.
fn small_slow_search(job: &Job) -> bool {
    degree(job) + 1.0 > 128.0 && 260 * job.dimension > 101_376
}

/// An input of `first.json` or `small-m.json` as a job: `l2-NxD`, fp16
/// where it says so.
fn first_job(record: &Value) -> Job {
    let name = record["input"].as_str().unwrap();
    let mut parts = name.split('-');
    let (n, d) = parts.nth(1).unwrap().split_once('x').unwrap();
    Job {
        doc_count: n.parse().unwrap(),
        dimension: d.parse().unwrap(),
        data_type: if parts.next() == Some("fp16") {
            DataType::HalfFloat
        } else {
            DataType::Float
        },
        m: u32::try_from(record["m"].as_u64().unwrap()).unwrap(),
        ..job(&builds()[0])
    }
}

#[test]
fn needs_what_a_process_s_first_build_takes() {
    let Value::Array(first) = fixture("first.json") else {
        panic!("first.json is a list")
    };
    assert_eq!(first.len(), 6);
    for record in &first {
        let job = first_job(record);
        let needed = RTX_4070.device_bytes_needed(&job);
        let first = record["first_peak_bytes"].as_u64().unwrap();
        let later = record["peak_bytes"].as_u64().unwrap();
        // The first build takes 40 to 42 MiB more at every size.
        let more = first - later;
        assert!((40 << 20..=42 << 20).contains(&more), "{}", record["input"]);
        assert!(needed >= first, "{}: {needed} for {first}", record["input"]);
        // A later build needs that less the 42 MiB the first loaded, which
        // the process keeps: still its own peak and more.
        let once_built = RTX_4070.device_bytes_needed_once_built(&job);
        assert_eq!(needed - once_built, 42 << 20, "{}", record["input"]);
        assert!(
            once_built >= later,
            "{}: {once_built} for {later}",
            record["input"]
        );
    }
}

#[test]
fn covers_a_later_build_s_peak_with_the_margin_alone() {
    // Every build of the grids follows a warm-up build in its process, so
    // its peak is a later build's: what the first loaded is not in it.
    for (name, tight, count) in [
        ("runs.json", "tight.json", 58),
        ("byte-runs.json", "tight.json", 24),
        ("binary-runs.json", "tight.json", 30),
        ("small-runs.json", "small-tight.json", 54),
        ("m-runs.json", "tight.json", 8),
        ("binary-m-runs.json", "tight.json", 14),
    ] {
        let builds = completed(name);
        assert_eq!(builds.len(), count, "{name}");
        for record in &builds {
            let job = job(record);
            // The forecast and the margin, without what the memory to
            // have free counts besides for lists filled unevenly.
            let margin = with_margin(&job);
            assert!(
                margin >= peak_with(record, tight),
                "{name}: {}",
                record["shape"]
            );
            let needed = RTX_4070.device_bytes_needed_once_built(&job);
            assert!(bytes(needed) >= margin, "{name}: {}", record["shape"]);
        }
    }
}

/// The small builds' peaks at other m: six inputs at m 4 to 128
/// (`small-m.json`), and at m 4 to 256 (`small-m-runs.json`), each after
/// a warm-up build.
#[test]
fn covers_a_small_build_s_peak_at_any_m() {
    let Value::Array(builds) = fixture("small-m.json") else {
        panic!("small-m.json is a list")
    };
    assert_eq!(builds.len(), 36);
    for record in &builds {
        let needed = RTX_4070.device_bytes_needed_once_built(&first_job(record));
        let peak = record["peak_bytes"].as_u64().unwrap();
        assert!(needed >= peak, "{record}: {needed}");
    }
    let builds = completed("small-m-runs.json");
    assert_eq!(builds.len(), 72);
    for record in &builds {
        let needed = bytes(RTX_4070.device_bytes_needed_once_built(&job(record)));
        let peak = peak_with(record, "small-tight.json");
        assert!(needed >= peak, "{}: {needed}", record["shape"]);
    }
}

#[test]
fn covers_a_last_batch_searched_whole() {
    // At m 31 a batch of 4,096 is searched by halves; the 2,616 or 3,616
    // vectors after the fourth are searched at once, on a larger buffer.
    // Peaks in MB, read on the 4070 as small-m.json's.
    for (doc_count, dimension, peak) in [
        (19_000, 128, 396),
        (20_000, 128, 547),
        (20_000, 352, 562),
        (20_000, 768, 595),
        (21_000, 128, 337),
    ] {
        let job = Job {
            doc_count,
            dimension,
            m: 31,
            ..job(&builds()[0])
        };
        let needed = RTX_4070.device_bytes_needed_once_built(&job) / 1_000_000;
        assert!(
            (peak..peak + peak / 8).contains(&needed),
            "{doc_count} x {dimension}: {needed} for {peak}"
        );
    }
}

/// Past the grids' dimensions (`wide-runs.json`: 2,048 to 16,000, built
/// in the 4070's own workspace), where the IVF-PQ build's rotation matrix
/// and its batch, the segment or a halved 65,536 rows, set the peak: the
/// memory to have free covers every build, and the forecast is within 10%
/// of it. 1,000 vectors of dimension 16,000 peaked at 1.43 GB, a GB of it
/// the rotation matrix.
#[test]
fn covers_the_peaks_of_wide_vectors() {
    let own = Fitted {
        workspace: LAPTOP_WORKSPACE,
        ..RTX_4070
    };
    // Its records hold no warm-up build, and one input has the warm-up's
    // 10,000 vectors.
    let Value::Array(builds) = fixture("wide-runs.json") else {
        panic!("wide-runs.json is a list")
    };
    assert_eq!(builds.len(), 12);
    for record in &builds {
        assert_eq!(record["task_status"], "COMPLETED_INDEX_BUILD");
        let job = job(record);
        let peak = record["device"]["peak_bytes"].as_f64().unwrap();
        let needed = bytes(own.device_bytes_needed_once_built(&job));
        assert!(needed >= peak, "{}: {needed} for {peak}", record["input"]);
        let off = own.device_peak_bytes(&job) / peak - 1.0;
        assert!(off.abs() <= 0.1, "{}: {off}", record["input"]);
    }
}

#[test]
fn holds_a_batch_of_no_more_vectors_than_the_job_has() {
    // 1,000 vectors of dimension 1,536 peak at 72 MiB in small-runs.json,
    // where a batch of 65,536 rows of them would take 384 MiB alone: the
    // batch holds the job's vectors. Of dimension 768 the model has 1,000
    // vectors peak in the search, whose rows are the job's vectors too, so
    // a float build and an fp16 one are those vectors' 2 bytes a value
    // apart.
    let float = Job {
        doc_count: 1_000,
        dimension: 768,
        ..job(&builds()[0])
    };
    let half = Job {
        data_type: DataType::HalfFloat,
        ..float.clone()
    };
    let apart = RTX_4070.device_peak_bytes(&float) - RTX_4070.device_peak_bytes(&half);
    assert!((apart - 1_000.0 * 768.0 * 2.0).abs() < 1.0, "{apart}");
}

/// fit.py's gates of the slow search, on the grids' shapes, and the
/// model's, on the kernel it finds, agree on every build fitted.
#[test]
fn finds_the_slow_search_where_the_grid_did() {
    for record in builds().into_iter().chain(completed("m-runs.json")) {
        let job = job(&record);
        let measured = job.dimension == 768 && job.m == 32;
        assert_eq!(RTX_4070.slow_search(&job), measured, "{}", record["shape"]);
    }
    let small = completed("small-runs.json")
        .into_iter()
        .chain(completed("small-m-runs.json"));
    for record in small {
        let job = job(&record);
        let gate = small_slow_search(&job);
        assert_eq!(RTX_4070.slow_search(&job), gate, "{}", record["shape"]);
    }
    // A GPU whose blocks can take d 768's 196,608-byte lookup table keeps
    // the fast search.
    let mut job = job(&builds()[0]);
    (job.dimension, job.m) = (768, 32);
    let larger = Fitted {
        cores: H100,
        ..RTX_4070
    };
    assert!(!larger.slow_search(&job));
}

/// The SXM H100's cores.
const H100: Cores = Cores {
    count: 132,
    threads: 2_048,
    blocks: 32,
    shared_memory: 233_472,
    shared_memory_per_block: 232_448,
    reserved_per_block: 1_024,
    capability: Capability { major: 9, minor: 0 },
};

#[test]
fn counts_the_lookup_tables_of_the_gpu_it_is_on() {
    let h100 = Fitted {
        cores: H100,
        ..RTX_4070
    };
    // Cores alike, but fewer: enough for the search to stay the peak, past
    // the IVF-PQ phase.
    let fewer = Fitted {
        cores: Cores { count: 80, ..H100 },
        ..RTX_4070
    };
    let of = |doc_count, dimension| Job {
        doc_count,
        dimension,
        m: 32,
        data_type: DataType::HalfFloat,
        ..job(&builds()[0])
    };
    // At d 1,536 each core runs 16 blocks, each with a table of 393,216
    // bytes in device memory. Both GPUs batch alike; the warp sort that
    // selects the candidates takes a few MB more on more cores.
    let tables = f64::from(52 * 16) * 393_216.0;
    for job in [of(20_000, 1_536), of(50_000, 1_536)] {
        let more = h100.device_peak_bytes(&job) - fewer.device_peak_bytes(&job);
        assert!(
            (tables..tables + 3e6).contains(&more),
            "{}: {more}",
            job.doc_count
        );
    }
    // With 5 lists probed the search has the same tables, past the IVF-PQ
    // phase where the 4070's are not.
    let five_lists = of(51_000, 1_536);
    assert!(h100.device_peak_bytes(&five_lists) > RTX_4070.device_peak_bytes(&five_lists));
    // Its shared memory holds the tables of d 768, the 4070's does not.
    let held = of(20_000, 768);
    assert!(h100.device_peak_bytes(&held) < RTX_4070.device_peak_bytes(&held));
}

#[test]
fn batches_the_search_by_the_workspace_of_the_gpu_it_is_on() {
    // 50,000 fp32 vectors at m 32: a full batch's buffer, a distance for
    // every vector and query, is 40% of 2 GiB less the rows' arrays, which
    // grow with the dimension. The 4070's workspace, a quarter of the
    // 8,585,216,000 bytes CUDA reports of it, is a little over 1 MiB under
    // 2 GiB, so there cuVS halves the batch from dimension 647, not 719.
    let own = Fitted {
        workspace: LAPTOP_WORKSPACE,
        ..RTX_4070
    };
    let of = |dimension| Job {
        doc_count: 50_000,
        dimension,
        m: 32,
        ..job(&builds()[0])
    };
    // Half the buffer, 2,048 x 50,048 distances, and what else the model
    // counts by a chunk's queries.
    let halved = 2_048.0 * 50_048.0 * 4.0;
    for dimension in [647, 700, 718] {
        let less =
            RTX_4070.device_peak_bytes(&of(dimension)) - own.device_peak_bytes(&of(dimension));
        assert!(
            (halved..halved + 15e6).contains(&less),
            "d {dimension}: {less}"
        );
    }
    for dimension in [128, 646, 719, 1_536] {
        let job = of(dimension);
        assert!(
            (RTX_4070.device_peak_bytes(&job) - own.device_peak_bytes(&job)).abs() < 1.0,
            "d {dimension}"
        );
    }
}

/// Past 50,000 vectors the search probes 5 lists, and from m 32, where its
/// kernel does not select the candidates, cuVS sizes its buffer of
/// distances by the 5 lists that hold the most. Vectors alike all fall in
/// one list, so such a build takes more than its forecast peak, which
/// counts the lists as twice an even share: the memory to have free counts
/// them at the most they can hold.
#[test]
fn needs_what_the_largest_lists_can_take() {
    let own = Fitted {
        workspace: LAPTOP_WORKSPACE,
        ..RTX_4070
    };
    let of = |doc_count, dimension, m| Job {
        doc_count,
        dimension,
        m,
        ..job(&builds()[0])
    };
    // Peaks in MB on the 4070, each of a second build on its handle, with
    // half the vectors copies of one, and a fifth of the 1M. Unlike, the
    // first 100,000 peaked at 104 MB. The 1M's peak is 8 MB past the
    // 1,285 MB the model counts with its largest lists full: the margin
    // covers it.
    for (doc_count, dimension, m, peak) in [
        (100_000, 128, 32, 897_u64),
        (60_000, 384, 64, 884),
        (1_000_000, 768, 32, 1_293),
    ] {
        let job = of(doc_count, dimension, m);
        let needed = own.device_bytes_needed_once_built(&job);
        assert!(
            needed >= peak * 1_000_000,
            "{doc_count} x {dimension}: {needed} for {peak} MB"
        );
        // The forecast stays that of lists filled evenly. For these
        // builds the memory to have free is at most the search's share of
        // the 4070's workspace more, 40% of it; a radix selection, from
        // m 64, can take it a little past that.
        let forecast = own.device_peak_bytes(&job);
        assert!(forecast < bytes(peak * 1_000_000), "{forecast}");
        let most = (forecast + 0.4 * bytes(LAPTOP_WORKSPACE)) * (1.0 + DEVICE_MARGIN);
        assert!(bytes(needed) <= most, "{needed} past {most}");
    }
    // At m 16 the kernel selects the candidates, and its buffer holds 65
    // of each list's, however many vectors the list holds; up to 50,000
    // vectors the search probes every list. For both, the forecast peak
    // and the margin alone: at 100,000 vectors its least, past 6%.
    for job in [of(100_000, 128, 16), of(50_000, 128, 32)] {
        let needed = own.device_bytes_needed_once_built(&job);
        let peak = own.device_peak_bytes(&job);
        let forecast = (peak * (1.0 + DEVICE_MARGIN)).max(peak + DEVICE_MARGIN_LEAST);
        assert!((bytes(needed) - forecast.ceil()).abs() < 1.0, "{needed}");
    }
}

/// cuVS prunes the graph 262,144 vectors at a time, two batches at once
/// past that many, which the graph phase's fit, with no build measured
/// between 250,000 and 500,000 vectors, counts too few of: the phase is at
/// least the graph and the pruning's batches.
#[test]
fn needs_what_the_pruning_takes_between_its_batches() {
    let own = Fitted {
        workspace: LAPTOP_WORKSPACE,
        ..RTX_4070
    };
    let of = |doc_count, m| Job {
        doc_count,
        dimension: 128,
        m,
        ..job(&builds()[0])
    };
    // Peaks in MB on the 4070 of a second build on its handle, measured
    // apart from the grids. Before the floor, the memory asked fell short
    // of the first two by 57 and 346 MB.
    for (doc_count, m, peak) in [
        (262_145, 16, 203_u64),
        (300_000, 128, 1_690),
        (250_000, 128, 1_027),
        (400_000, 64, 950),
        (500_000, 32, 528),
    ] {
        let job = of(doc_count, m);
        let needed = own.device_bytes_needed_once_built(&job);
        assert!(
            needed >= peak * 1_000_000,
            "{doc_count} at m {m}: {needed} for {peak} MB"
        );
        assert!(
            with_margin(&job) >= bytes(peak * 1_000_000),
            "{doc_count} at m {m}"
        );
    }
    // Where the graph and its pruning set a small build's peak, it can take
    // more than 6% past them: the first two peaked past the 6% asked, which
    // the least margin covers. The other three stay within 6% or peak in
    // another phase. Peaks in whole MB, rounded down, measured as above.
    for (doc_count, dimension, m, peak) in [
        (262_145, 8, 4, 54_u64),
        (300_000, 8, 2, 29),
        (262_145, 8, 1, 16),
        (400_000, 16, 8, 121),
        (270_000, 8, 16, 205),
    ] {
        let job = Job {
            dimension,
            ..of(doc_count, m)
        };
        let needed = own.device_bytes_needed_once_built(&job);
        assert!(
            needed >= (peak + 1) * 1_000_000,
            "{doc_count} x {dimension} at m {m}: {needed} for {peak} MB"
        );
    }
    // The floor is the graph and the batches, which the peak passed by
    // 0.6 MB at 262,145 vectors at m 16.
    let first = of(262_145, 16);
    let (n, g) = (262_145.0, 64.0);
    assert!((RTX_4070.device_peak_bytes(&first) - (4.0 * n * g + pruned(n, g))).abs() < 1.0);
    // A binary build's too, past its dataset, n d / 8 bytes: 262,145
    // vectors of 256 bits at m 16, which its fit alone puts at 151 MB and
    // the floor at 211 MB.
    let binary = Job {
        data_type: DataType::Binary,
        dimension: 256,
        ..first
    };
    let Ok(GraphParams::Binary(params)) = binary.graph_params() else {
        panic!("binary vectors build over NN-descent")
    };
    let g = f64::from(params.graph_degree);
    assert!(
        (RTX_4070.device_peak_bytes(&binary) - (n * 256.0 / 8.0 + 4.0 * n * g + pruned(n, g)))
            .abs()
            < 1.0
    );
}

#[test]
fn counts_the_radix_selection_of_the_gpu_it_is_on() {
    // At m 64 the search keeps 257 candidates, past the 256 a warp sort
    // selects: RAFT's radix selection buffers a 32nd of each row for as
    // many rows as fill the cores ten times over. On 142 cores that is
    // 4,096 rows of 49,920 distances, 101 MB, where the 4070's 36 cores
    // take 27 MB.
    let more_cores = Fitted {
        cores: Cores {
            count: 142,
            ..Cores::RTX_4070_LAPTOP
        },
        ..RTX_4070
    };
    let job = Job {
        doc_count: 49_900,
        dimension: 128,
        m: 64,
        ..job(&builds()[0])
    };
    let more = more_cores.device_peak_bytes(&job) - RTX_4070.device_peak_bytes(&job);
    let buffers = |rows: f64| rows * 1_536.0 * 16.0;
    assert!(
        (more - (buffers(4_096.0) - buffers(1_080.0))).abs() < 1.0,
        "{more}"
    );
}

#[test]
fn finds_no_search_kernel_for_the_widest_inner_product_vectors() {
    let of = |dimension, space_type, data_type| Job {
        doc_count: 10_000,
        dimension,
        space_type,
        data_type,
        ..job(&builds()[0])
    };
    let inner = |dimension| of(dimension, SpaceType::InnerProduct, DataType::Float);
    // 8 bytes a rotated dimension in a block's 99 KiB: 12,672 dimensions,
    // and a dimension of no multiple of 4 rotates to a quarter more.
    for (dimension, kernel) in [
        (12_672, true),
        (12_676, false),
        (10_140, true),
        (10_141, false),
        (16_000, false),
    ] {
        assert_eq!(
            RTX_4070.has_search_kernel(&inner(dimension)),
            kernel,
            "{dimension}"
        );
    }
    // The fp16 and byte builds search the same differences.
    for data_type in [DataType::HalfFloat, DataType::Byte] {
        let job = of(12_676, SpaceType::InnerProduct, data_type);
        assert!(!RTX_4070.has_search_kernel(&job));
    }
    // L2 keeps 4 bytes a dimension; an H100's block holds 227 KiB; a
    // binary build searches no IVF-PQ index; a job of no vectors fails
    // its parameters before any search.
    assert!(RTX_4070.has_search_kernel(&of(16_000, SpaceType::L2, DataType::Float)));
    let h100 = Fitted {
        cores: H100,
        ..RTX_4070
    };
    assert!(h100.has_search_kernel(&inner(16_000)));
    let binary = of(16_000, SpaceType::InnerProduct, DataType::Binary);
    assert!(RTX_4070.has_search_kernel(&binary));
    let empty = Job {
        doc_count: 0,
        ..inner(16_000)
    };
    assert!(RTX_4070.has_search_kernel(&empty));
}

#[test]
fn never_forecasts_less_device_memory_than_the_ivf_pq_build_or_graph_takes() {
    for (doc_count, dimension, m) in [(5_000_000, 128, 32), (10_000_000, 768, 16)] {
        let job = Job {
            doc_count,
            dimension,
            m,
            ..job(&builds()[0])
        };
        let (n, g) = (f64::from(doc_count), f64::from(4 * m));
        let (params, dataset) = ivf_pq_inputs(&job);
        let ivf_pq = bytes(ivf_pq_build_bytes(&params, dataset, RTX_4070.workspace));
        assert!(RTX_4070.device_peak_bytes(&job) >= ivf_pq.max(4.0 * n * g));
    }
}

/// Relative errors, `predicted / observed - 1`, as fit.py summarizes them.
#[derive(Debug)]
struct Errors {
    median_abs: f64,
    max_abs: f64,
    most_under: f64,
}

impl Errors {
    fn of(pairs: impl IntoIterator<Item = (f64, f64)>) -> Self {
        let relative: Vec<f64> = pairs.into_iter().map(|(p, y)| p / y - 1.0).collect();
        let mut abs: Vec<f64> = relative.iter().map(|e| e.abs()).collect();
        abs.sort_by(f64::total_cmp);
        let mid = abs.len() / 2;
        let median_abs = if abs.len().is_multiple_of(2) {
            f64::midpoint(abs[mid - 1], abs[mid])
        } else {
            abs[mid]
        };
        Self {
            median_abs,
            max_abs: abs[abs.len() - 1],
            most_under: relative.iter().copied().fold(0.0, f64::min),
        }
    }

    /// The half unit of the fourth decimal fit.py rounds errors to.
    const HALF_UNIT: f64 = 0.000_05;

    /// fits.json's errors of `model` on the builds it was fitted to.
    fn trained(fits: &Value, model: &str) -> Self {
        Self::at(&fits[model]["train"])
    }

    /// The errors fit.py wrote at `errors`.
    fn at(errors: &Value) -> Self {
        let number = |key: &str| errors[key].as_f64().unwrap();
        Self {
            median_abs: number("median_abs"),
            max_abs: number("max_abs"),
            most_under: number("most_under"),
        }
    }

    /// The same as `fitted` once rounded as fit.py rounds them.
    fn rounds_to(&self, fitted: &Self) -> bool {
        let near = |mine: f64, written: f64| (mine - written).abs() <= Self::HALF_UNIT + 1e-12;
        near(self.median_abs, fitted.median_abs)
            && near(self.max_abs, fitted.max_abs)
            && near(self.most_under, fitted.most_under)
    }

    /// No worse than `bound` on the median, the largest and the most under.
    fn within(&self, bound: &Self) -> bool {
        self.median_abs <= bound.median_abs && self.within_spread(bound)
    }

    /// No worse than `bound` on the largest and the most under.
    fn within_spread(&self, bound: &Self) -> bool {
        self.max_abs <= bound.max_abs && self.most_under >= bound.most_under
    }
}

/// One stage's seconds of a forecast.
type StageOf = fn(&Stages) -> f64;

/// How far the float transfer models may miss a byte or binary build's
/// download or upload. Those blobs and files are small, and LocalStack's
/// own spread on transfers of a fraction of a second is wider than any one
/// grid's fit: in the session of the float grid, whose transfers fitted
/// within 20 and 24%, the binary grid's downloads missed by up to 45% and
/// its uploads by 34%. A blob counted at the wrong size would miss by a
/// factor of two or more. The forecast corrects transfer times from the
/// jobs that end.
const TRANSFER_SPREAD: f64 = 0.5;

/// The float transfer models on `builds`, each within [`TRANSFER_SPREAD`].
fn assert_transfers_within_spread(builds: &[Value]) {
    let stages: [(&str, StageOf); 2] = [("download", |s| s.download), ("upload", |s| s.upload)];
    for (key, of) in stages {
        let errors = Errors::of(builds.iter().map(|r| {
            let observed = r["seconds"][key].as_f64().unwrap();
            (of(&RTX_4070.stages(&job(r))), observed)
        }));
        assert!(errors.max_abs <= TRANSFER_SPREAD, "{key}: {errors:?}");
    }
}

#[test]
fn predicts_byte_builds_as_closely_as_the_float_ones() {
    let fits = fixture("fits.json");
    let bytes = completed("byte-runs.json");
    assert_eq!(bytes.len(), 24);
    // The build: as close as on the builds fitted. The transfers: within
    // LocalStack's spread.
    let errors = Errors::of(bytes.iter().map(|r| {
        let observed = r["seconds"]["build"].as_f64().unwrap();
        (RTX_4070.stages(&job(r)).build, observed)
    }));
    let trained = Errors::trained(&fits, "build_seconds");
    assert!(errors.within(&trained), "build: {errors:?}, {trained:?}");
    assert_transfers_within_spread(&bytes);

    // The device peak: within 1%, about as close as on the builds fitted
    // (0.9%), its batch a byte a value; and within the margin.
    let errors = Errors::of(
        bytes
            .iter()
            .map(|r| (RTX_4070.device_peak_bytes(&job(r)), peak(r))),
    );
    let close = Errors {
        median_abs: 0.003,
        max_abs: 0.01,
        most_under: -0.01,
    };
    assert!(errors.within(&close), "device peak: {errors:?}");
    for record in &bytes {
        assert!(
            with_margin(&job(record)) >= peak(record),
            "{}",
            record["shape"]
        );
    }

    // The file: as close as for the builds fitted, which fits.json rounds
    // to none.
    for record in &bytes {
        let observed = record["file_size"].as_f64().unwrap();
        let predicted = Fitted::file_bytes(&job(record));
        assert!(
            (predicted / observed - 1.0).abs() < 1e-4,
            "file bytes of {}: {predicted} for {observed}",
            record["shape"]
        );
    }
}

#[test]
fn costs_what_the_binary_fit_says() {
    let fits = fixture("binary-fits.json");
    let builds = completed("binary-runs.json");
    assert_eq!(builds.len(), 30);
    let device = &fits["device_peak_bytes"];
    let rows = device["rows"].as_f64().unwrap();
    for record in &builds {
        let job = job(record);
        let shape = &record["shape"];
        let n = shape["doc_count"].as_f64().unwrap();
        let d = shape["dimension"].as_f64().unwrap();
        let g = 4.0 * shape["m"].as_f64().unwrap();
        let build = binary_build_seconds(&fits, record);
        close(RTX_4070.stages(&job).build, build, "build seconds", record);
        let file = evaluate(
            &fits["file_bytes"]["terms"],
            &[
                ("1", 1.0),
                ("n d / 8", n * d / 8.0),
                ("n g", n * g),
                ("n", n),
            ],
        );
        close(Fitted::file_bytes(&job), file, "file bytes", record);
        let nn_descent = n * d / 8.0
            + 4.0 * n * g
            + evaluate(
                &device["nn_descent_phase"],
                &[("1", 1.0), ("n", n), ("n g", n * g)],
            );
        let graph = (4.0 * n * g
            + evaluate(
                &device["graph_phase"],
                &[
                    ("1", 1.0),
                    ("n g", n * g),
                    ("min(n, rows) g", n.min(rows) * g),
                ],
            ))
        .max(4.0 * n * g + pruned(n, g));
        close(
            RTX_4070.device_peak_bytes(&job),
            n * d / 8.0 + nn_descent.max(graph),
            "device peak",
            record,
        );
        // The margin covers every peak.
        assert!(
            with_margin(&job) >= record["device"]["peak_bytes"].as_f64().unwrap(),
            "{shape}"
        );
    }
    // The transfers are the float models', within LocalStack's spread.
    assert_transfers_within_spread(&builds);
}

/// The binary builds at m 64 to 192 (`binary-m-runs.json`) cost the seconds
/// `binary-fits.json` says, which were fitted to them as well: the model's
/// errors are those fit.py reports.
#[test]
fn costs_what_the_binary_fit_says_at_wider_graphs() {
    let fits = fixture("binary-fits.json");
    let wider = completed("binary-m-runs.json");
    assert_eq!(wider.len(), 14);
    for record in &wider {
        let build = RTX_4070.stages(&job(record)).build;
        let fitted = binary_build_seconds(&fits, record);
        close(build, fitted, "build seconds", record);
    }
    let all: Vec<Value> = completed("binary-runs.json")
        .into_iter()
        .chain(wider)
        .collect();
    for (errors_of, held_out) in [("train", false), ("held_out", true)] {
        let errors = Errors::of(
            all.iter()
                .filter(|r| {
                    let n = r["shape"]["doc_count"].as_u64().unwrap();
                    [250_000, 750_000].contains(&n) == held_out
                })
                .map(|r| {
                    let observed = r["seconds"]["build"].as_f64().unwrap();
                    (RTX_4070.stages(&job(r)).build, observed)
                }),
        );
        let fitted = Errors::at(&fits["build_seconds"][errors_of]);
        assert!(
            errors.rounds_to(&fitted),
            "{errors_of}: {errors:?}, {fitted:?}"
        );
    }
}

/// A binary build's seconds by `binary-fits.json`, its terms as fit.py's
/// `BINARY_TERMS` takes them: d counts bits, and the degree is m x 4.
fn binary_build_seconds(fits: &Value, record: &Value) -> f64 {
    let shape = &record["shape"];
    let n = shape["doc_count"].as_f64().unwrap();
    let d = shape["dimension"].as_f64().unwrap();
    let g = 4.0 * shape["m"].as_f64().unwrap();
    evaluate(
        &fits["build_seconds"]["terms"],
        &[
            ("1", 1.0),
            ("n d", n * d),
            ("n g", n * g),
            ("n g^2", n * g * g),
            ("n g^2 d", n * g * g * d),
            ("n max((g/256)^4 - 1, 0)", wide(n, g)),
        ],
    )
}

#[test]
fn takes_the_binary_cpu_build_the_fit_says() {
    let fits = fixture("binary-fits.json");
    let template = job(&completed("binary-runs.json")[0]);
    let Value::Array(cpu) = fixture("binary-cpu.json") else {
        panic!("binary-cpu.json is a list")
    };
    assert_eq!(cpu.len(), 14);
    for record in &cpu {
        let shape = &record["shape"];
        let n = shape["doc_count"].as_f64().unwrap();
        let d = shape["dimension"].as_f64().unwrap();
        let job = Job {
            doc_count: u32::try_from(shape["doc_count"].as_u64().unwrap()).unwrap(),
            dimension: u32::try_from(shape["dimension"].as_u64().unwrap()).unwrap(),
            ..template.clone()
        };
        let (threads, key) = match record["threads"].as_u64().unwrap() {
            1 => (CpuThreads::One, "cpu_seconds_1_threads"),
            4 => (CpuThreads::Four, "cpu_seconds_4_threads"),
            other => panic!("{other} threads"),
        };
        let fit = evaluate(
            &fits[key]["terms"],
            &[
                ("1", 1.0),
                ("n log2(n)", n * n.log2()),
                ("n log2(n) d", n * n.log2() * d),
            ],
        );
        close(
            Fitted::cpu_seconds(&job, threads).unwrap(),
            fit,
            key,
            record,
        );
    }
}

/// A data node builds a byte segment, over `SQ8_direct_signed`, in about
/// the time of a float one of its shape, so the CPU model is the float
/// one: each byte build within a fifth of the float build's seconds.
#[test]
fn takes_a_byte_cpu_build_for_a_float_one() {
    let float = fixture("cpu.json");
    let Value::Array(builds) = fixture("byte-cpu.json") else {
        panic!("byte-cpu.json is a list")
    };
    assert_eq!(builds.len(), 16);
    for record in &builds {
        assert_eq!(record["shape"]["data_type"], "byte");
        let key = |r: &Value| {
            (
                r["shape"]["doc_count"].clone(),
                r["shape"]["dimension"].clone(),
                r["threads"].clone(),
            )
        };
        let twin = float
            .as_array()
            .unwrap()
            .iter()
            .find(|r| key(r) == key(record))
            .unwrap();
        let ratio = record["seconds"].as_f64().unwrap() / twin["seconds"].as_f64().unwrap();
        assert!((0.8..=1.2).contains(&ratio), "{}: {ratio}", record["shape"]);
    }
}

#[test]
fn counts_a_byte_value_as_one_byte() {
    // Blob, file and upload see a byte vector of d values as a float one of
    // d / 4; the IVF-PQ build's batch on the device holds 1 byte a value
    // where float takes 4, which shows where that phase is the peak, as for
    // 100,000 vectors of dimension 768.
    let float = Job {
        doc_count: 100_000,
        dimension: 768,
        ..job(&builds()[0])
    };
    let byte = Job {
        data_type: DataType::Byte,
        ..float.clone()
    };
    let quarter = Job {
        dimension: float.dimension / 4,
        ..float.clone()
    };
    let (b, q) = (RTX_4070.stages(&byte), RTX_4070.stages(&quarter));
    assert_eq!((b.download, b.upload), (q.download, q.upload));
    assert_eq!(Fitted::file_bytes(&byte), Fitted::file_bytes(&quarter));
    let batch = 65_536.0 * f64::from(float.dimension);
    let saved = RTX_4070.device_peak_bytes(&float) - RTX_4070.device_peak_bytes(&byte);
    assert!((saved - 3.0 * batch).abs() < 1.0, "{saved}");
}

#[test]
fn takes_the_cpu_build_the_fit_says() {
    let fits = fixture("fits.json");
    let Value::Array(builds) = fixture("cpu.json") else {
        panic!("cpu.json is a list")
    };
    let template = job(&self::builds()[0]);
    for record in builds {
        let shape = &record["shape"];
        let n = shape["doc_count"].as_f64().unwrap();
        let d = shape["dimension"].as_f64().unwrap();
        let job = Job {
            doc_count: u32::try_from(shape["doc_count"].as_u64().unwrap()).unwrap(),
            dimension: u32::try_from(shape["dimension"].as_u64().unwrap()).unwrap(),
            ..template.clone()
        };
        let (threads, key) = match record["threads"].as_u64().unwrap() {
            1 => (CpuThreads::One, "cpu_seconds_1_threads"),
            4 => (CpuThreads::Four, "cpu_seconds_4_threads"),
            other => panic!("{other} threads"),
        };
        let fit = evaluate(
            &fits[key]["terms"],
            &[
                ("1", 1.0),
                ("n log2(n)", n * n.log2()),
                ("n log2(n) d", n * n.log2() * d),
            ],
        );
        close(
            Fitted::cpu_seconds(&job, threads).unwrap(),
            fit,
            key,
            &record,
        );
    }
}

#[test]
fn says_no_cpu_build_past_the_m_it_was_measured_at() {
    // Every CPU build measured is at m 16, the request's.
    for template in [job(&builds()[0]), job(&completed("binary-runs.json")[0])] {
        let at = |m| Job {
            m,
            ..template.clone()
        };
        for threads in [CpuThreads::One, CpuThreads::Four] {
            let measured = Fitted::cpu_seconds(&at(16), threads);
            assert!(measured.is_some());
            assert_eq!(Fitted::cpu_seconds(&at(8), threads), measured);
            assert_eq!(Fitted::cpu_seconds(&at(17), threads), None);
            assert_eq!(Fitted::cpu_seconds(&at(64), threads), None);
        }
    }
    // The request's m, which the data node builds at, not the one the
    // service lowers it to: 100 vectors at m 32 build here at m 12.
    let few = |m| Job {
        doc_count: 100,
        m,
        ..job(&builds()[0])
    };
    assert_eq!(degree(&few(32)), 48.0);
    assert_eq!(Fitted::cpu_seconds(&few(32), CpuThreads::Four), None);
    assert!(Fitted::cpu_seconds(&few(16), CpuThreads::Four).is_some());
}

/// The projection's model against what `knn-write`'s `projection_cost`
/// test measured it to take (`fixtures/grid/projection.json`) where it built
/// layer 1: within half and three times of each at m 4 or more, the spread
/// its fit left between vectors in clusters apart and overlapping, and
/// within six times at m 2, where layer 1 takes far less than the model
/// counts.
#[test]
fn models_the_projection_within_its_spread() {
    let Value::Array(records) = fixture("projection.json") else {
        panic!("projection.json is a list")
    };
    let mut checked = 0;
    for record in records.iter().filter(|r| r["outcome"] == "projected") {
        let number = |key: &str| record[key].as_u64().unwrap();
        let job = Job {
            doc_count: u32::try_from(number("n")).unwrap(),
            dimension: u32::try_from(number("dimension")).unwrap(),
            m: u32::try_from(number("m")).unwrap(),
            ef_construction: i32::try_from(number("ef_construction")).unwrap(),
            project_link_to_base_layer: true,
            ..job(&builds()[0])
        };
        // The service lowers no m of these counts.
        let degree = job.graph_params().unwrap().degree_for(job.doc_count);
        assert_eq!(degree, u32::try_from(number("degree")).unwrap());
        let model = Fitted {
            projection_threads: NonZeroUsize::new(usize::try_from(number("threads")).unwrap())
                .unwrap(),
            ..RTX_4070
        };
        let ratio = model.projection_seconds(&job) / record["seconds"].as_f64().unwrap();
        let most = if job.m == 2 { 6.0 } else { 3.0 };
        assert!((0.5..=most).contains(&ratio), "{ratio}: {record}");
        checked += 1;
    }
    assert!(checked >= 50, "{checked} records");
}
