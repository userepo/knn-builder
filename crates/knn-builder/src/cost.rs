//! What a job costs: each stage's seconds, its index file's size and the
//! device memory its build takes at its peak, as fitted to 40 of a grid of
//! 58 builds on an RTX 4070 Laptop GPU against LocalStack, the rest left
//! out to score the fit (`fixtures/grid/fits.json`, by
//! `tools/grid/fit.py`). The times are the forecast's starting point, which
//! completed jobs then correct. The sizes should hold on any GPU of 8 GB or
//! more running the same cuVS: its graph optimization batches a fixed
//! number of rows; its IVF-PQ build and search batch by the workspace, a
//! quarter of the device's memory capped at 2 GiB (`knn_gpu::Gpu`), and
//! both are planned in the GPU's own ([`Fitted::workspace`]), which on an
//! 8 GB GPU like the 4070 is a little under the cap and halves some
//! batches sooner;
//! and what the search takes besides, which grows with the GPU's cores (its
//! lookup tables where shared memory does not hold them, and its
//! selection's buffers), is counted for the cores it has
//! (`knn_gpu::SearchPlan`). Larger GPUs were measured only at 1M vectors
//! and m 16: on a T4 and an A10G (`fixtures/ea7db9f/bench-cloud*`), 313 of
//! 350 float and byte builds peaked within 2% of the model and 27 lower.
//! The other 10 peaked about 125 MiB higher, past the margin, as the
//! process kept that much more after them.
//!
//! The terms: n vectors of dimension d, s bytes a value on the device (2
//! for `half_float`, whose vectors are converted on download, 1 for
//! `byte`), graph degree g. The IVF-PQ build's k-means and its search cost
//! about n^1.5 d, the graph's optimization n g^2, moving the vectors to the
//! device, a batch at a time, n d s. Past degree 256, m 64, a build takes
//! longer by about n ((g/256)^4 - 1): its time is fitted to builds at m 64
//! to 192 as well (`fixtures/grid/m-runs.json`: 5 fitted, 3 left out).
//!
//! A build of at most 50,000 vectors probes every IVF-PQ list, not 5, and
//! has models of its own, fitted by `tools/grid/fit.py small` to builds of
//! 1,000 to 50,000 vectors (`fixtures/grid/small-runs.json`,
//! `small-fits.json`). Its time, fitted to 118 builds at m 4 to 256, 104 of
//! them different (with `small-m-runs.json`), is about n p d over its p =
//! sqrt(n) lists, a lookup table for each vector and list: within 8% at the
//! median, though one build of 0.7 s took four times what the model says.
//! At its device peak the search takes part as well, fitted to the 78
//! builds at m 4 to 128 that peak in it (with `small-m.json`): its buffer
//! holds the distances of up to 4,096 vectors at a time, 475 MB of them for
//! 50,000 vectors at m 16 and 820 MB at m 32, or 410 MB where cuVS halves
//! the batch: in fp32, from 719 dimensions in a workspace of 2 GiB and from
//! 647 in the 4070's own, a little under it.
//!
//! The models were not fitted to byte builds, only checked against them
//! (`fixtures/grid/byte-runs.json`): their device peaks, stage times and
//! file sizes come as close as those of the builds fitted, but a byte build
//! takes about as long as a float one, so the build's time counts a byte
//! value as 4 bytes. A data node's own byte build takes as long as a float
//! one too (`byte-cpu.json`).
//!
//! A binary build, NN-descent in Hamming distance with d counting bits, has
//! models of its own, fitted to 22 of 30 builds by `tools/grid/fit.py
//! binary` (`fixtures/grid/binary-runs.json`, `binary-fits.json`): its time
//! about n d and n g^2 d, NN-descent comparing each node with pairs of its
//! candidates, and past degree 256 the term of the float builds, fitted to
//! 12 of 14 builds at m 64 to 192 as well (`binary-m-runs.json`); its
//! device peak the dataset, n d / 8 bytes, and the larger of NN-descent's
//! phase (a copy of the dataset and its graph) and the graph's optimization
//! (the graph and a buffer over at most 520,000 rows, at least the batches
//! cuVS prunes it in); its file's size by terms of a float file's form,
//! fitted anew. Its transfers are the float models', a binary blob being
//! n d / 8 bytes, and well within their spread. A data node's own binary
//! build, Faiss's binary HNSW, has its CPU model too (`binary-cpu.json`),
//! as fast on 4 threads as the GPU's NN-descent at 500,000 vectors of 1,024
//! bits.
//!
//! Beside them, the build a data node runs itself when the service refuses
//! a segment: Faiss's HNSW over the float vectors (M 16,
//! `ef_construction` 100), timed with faiss-cpu 1.15.1 on the same machine's CPU on 1 and 4
//! threads. An insertion visits about log n nodes, each a distance over d
//! values and the bookkeeping around it. It under-estimates by 14 to 23% at
//! 500,000 vectors, where HNSW slows faster than n log n, and a data node's
//! CPU is not this one.
//!
//! And the projection a job may ask for, on the CPU between the build and
//! the write, timed under WSL on the same machine's i9-14900HX on 8
//! threads, a quarter of its 32 as the service takes, over 100,000 to
//! 1,000,000 vectors of 128 and 768 dimensions at m 2 to 32 in 20 clusters,
//! far apart and overlapping (`fixtures/grid/projection.json`, by
//! `knn-write`'s `projection_cost` test): the gate's search over the graph,
//! about n g; layer 1, about p ef sqrt(d) m^(1/3) for its p = n / m nodes;
//! and its links, about n g again. The whole is within 0.57 to 2.4 times
//! of each projection timed at m 4 or more, overlapping clusters the
//! slower, and 5.2 times the one at m 2, where a level's rows hold a link
//! or two and a search visits few nodes. Layer 1 runs 6.3 to 6.5 times as
//! fast on 8 threads as on one, a little more than the share of 5% done
//! on one thread that the model counts would give; on 16 and 32 threads,
//! this CPU's slower cores among them, it runs 8.4 to 10.2 times as fast,
//! which the model does not count. It is counted in full whenever a job
//! asks, though the gate leaves a graph that is already connected as
//! built after its search alone.
//!
//! And the recall check, on the CPU beside the write: its exact neighbors,
//! a pass over every vector for each query, about q n d for q queries; and
//! its searches, about 1.3 ms a query at efSearch 100 (knn-inspect's, on
//! the same machine). Timed in the service on the same machine's 32
//! threads, the median of five jobs each at 100 queries over 1M vectors:
//! 3.8 s for cohere-768 and 4.9 s for gist-960 as float, 3.7 s as
//! `half_float`, 3.6 s as byte and 0.4 s as binary, so 4.9e-11 s a float
//! or `half_float` value, 4.5e-11 s a byte one and 3.3e-12 s a bit. On 4
//! threads the exact neighbors take 2.5 to 3.9 times as long, which the
//! model does not count.

use std::num::NonZeroUsize;

use knn_gpu::{
    BuildParams, Cores, Dataset, SearchChunk, SearchPlan, ivf_pq_build_bytes, ivf_pq_index_bytes,
    pruning_workspace,
};

use crate::{DataType, GraphParams, Job};

/// The threads a data node builds a graph on itself
/// (`knn.algo_param.index_thread_qty`): the two its CPU build was measured
/// on, k-NN's defaults for a node of fewer than 32 processors and of 32 or
/// more.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuThreads {
    /// One thread.
    One,
    /// Four threads.
    Four,
}

/// The fitted models, for one GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitted {
    /// The GPU's cores.
    pub cores: Cores,
    /// The workspace its builds plan their batches by, in bytes
    /// (`knn_gpu::Gpu::workspace`).
    pub workspace: u64,
    /// The threads the projection builds layer 1 on.
    pub projection_threads: NonZeroUsize,
}

/// The machine the models were fitted on: the RTX 4070 Laptop GPU, with the
/// most workspace a build plans by, in which every build fitted batches as
/// in the 4070's own, and a quarter of its CPU's 32 threads.
impl Default for Fitted {
    fn default() -> Self {
        Self {
            cores: Cores::RTX_4070_LAPTOP,
            workspace: SearchPlan::MOST_WORKSPACE,
            projection_threads: NonZeroUsize::MIN.saturating_add(7),
        }
    }
}

/// Each stage's seconds, and the projection's and the recall check's apart
/// from the upload's they come before and beside.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stages {
    /// Reading the blobs' sizes and downloading them.
    pub download: f64,
    /// Building the graph.
    pub build: f64,
    /// Projecting layer-1 links into the graph, in the upload stage before
    /// the write: 0 for a job that does not ask.
    pub projection: f64,
    /// Writing and uploading the index.
    pub upload: f64,
    /// The recall check, beside the write, in the upload stage: 0 for a
    /// job without one. The stage takes the longer of the two.
    pub check: f64,
}

impl Stages {
    /// The upload stage's seconds: the projection, then the longer of the
    /// write and the recall check.
    #[must_use]
    pub fn upload_stage(&self) -> f64 {
        self.projection + self.upload.max(self.check)
    }
}

/// A job's sizes, as the models take them.
#[derive(Debug, Clone, Copy)]
struct Shape {
    n: f64,
    d: f64,
    /// Bytes a value on the device and in the file.
    s: f64,
    /// Bytes a value as the build's time counts it.
    build_s: f64,
    /// Bytes a value in the vector blob.
    blob_s: f64,
    /// Bytes a value in the index file: none when it leaves the vectors
    /// out.
    file_s: f64,
    /// A binary build, NN-descent in Hamming distance, whose d counts bits.
    binary: bool,
    /// The graph degree.
    g: f64,
    /// The parameters of an IVF-PQ build.
    ivf_pq: Option<BuildParams>,
}

impl Shape {
    fn of(job: &Job) -> Self {
        // A binary dimension counts bits, an eighth of a byte each.
        let s = match job.data_type {
            DataType::Float => 4.0,
            DataType::HalfFloat => 2.0,
            DataType::Byte => 1.0,
            DataType::Binary => 0.125,
        };
        // A job whose parameters fail is built by no one; its forecast
        // only has to be finite.
        let degree = job.graph_degree().unwrap_or(0);
        let ivf_pq = match job.graph_params() {
            Ok(GraphParams::IvfPq(params)) => Some(params),
            Ok(GraphParams::Binary(_)) | Err(_) => None,
        };
        Self {
            n: f64::from(job.doc_count),
            d: f64::from(job.dimension),
            s,
            build_s: if job.data_type == DataType::Byte {
                4.0
            } else {
                s
            },
            // A byte blob holds a byte a value. A `half_float` blob holds
            // fp16 values from a half_float field or fp32 values from a
            // float field with the fp16 quantizer, which only its size
            // tells apart once the download starts: counted as fp32 until
            // then.
            blob_s: match job.data_type {
                DataType::Byte | DataType::Binary => s,
                DataType::Float | DataType::HalfFloat => 4.0,
            },
            file_s: if job.skip_stored_vectors { 0.0 } else { s },
            binary: job.data_type == DataType::Binary,
            g: f64::from(degree),
            ivf_pq,
        }
    }
}

/// The build's seconds with all of its `lists` IVF-PQ lists probed. `fused`
/// and `slow` say which search it runs ([`knn_gpu::Kernel::fused`],
/// [`Fitted::slow_search`]).
fn every_list_seconds(x: &Shape, lists: f64, fused: bool, slow: bool) -> f64 {
    let (n, d) = (x.n, x.d);
    let when = |gate: bool| if gate { 1.0 } else { 0.0 };
    0.120_842_835_348_541_62
        + 0.000_906_893_143_314_841_1 * d
        + 0.000_819_813_225_770_275_4 * when(n < FEW_VECTORS) * d
        + 8.209_644_027_958_041e-10 * n * lists * d
        + 2.914_530_704_452_300_6e-12 * n * n
        + 3.771_537_829_765_602e-10 * n * lists * x.g
        + 4.071_399_997_739_380_5e-10 * when(fused) * n * lists * d
        + 1.329_504_333_457_151_4e-9 * when(slow) * n * lists * d
        + 7.057_552_784_371_646e-12 * when(slow) * n * n * d
        + 4.906_445_482_892_092e-6 * wide(x)
}

/// Past this graph degree, m 64, a build takes longer by about
/// n ((g/256)^4 - 1) times a constant ([`wide`]), over IVF-PQ or
/// NN-descent alike: fitted to builds at m 80 to 256
/// (`fixtures/grid/small-m-runs.json`) and at m 128 and 192 (`m-runs.json`,
/// `binary-m-runs.json`); at m 64 the other terms come within 20%. Far past
/// it, that is about 1e-15 n g^4 seconds on the RTX 4070: at m 128, 1M
/// vectors of dimension 128 took 104 s, three times what the other terms
/// say. cuVS's pruning of the graph would explain it: it makes about
/// n g^3 comparisons, and its blocks keep 32 bytes a degree in shared
/// memory, so that past about 256 fewer of them fit on a core.
const WIDE_DEGREE: f64 = 256.0;

/// The m of every CPU build the CPU's seconds are fitted to.
const CPU_MEASURED_M: u32 = 16;

/// The term of a build's seconds past [`WIDE_DEGREE`]: 0 up to it.
fn wide(x: &Shape) -> f64 {
    x.n * ((x.g / WIDE_DEGREE).powi(4) - 1.0).max(0.0)
}

/// The bytes cuVS's pruning of `job`'s graph takes ([`pruning_workspace`]).
fn pruning(job: &Job) -> f64 {
    let degree = job.graph_degree().unwrap_or(0);
    #[expect(
        clippy::cast_precision_loss,
        reason = "bytes of a few GB, exact in f64"
    )]
    let bytes = pruning_workspace(job.doc_count, degree) as f64;
    bytes
}

/// The parameters and dataset of the IVF-PQ search that seeds `job`'s
/// graph: `None` for a binary job and one whose parameters fail.
fn search_inputs(job: &Job) -> Option<(BuildParams, Dataset)> {
    let Ok(GraphParams::IvfPq(params)) = job.graph_params() else {
        return None;
    };
    let value_bytes = match job.data_type {
        DataType::Float => 4,
        DataType::HalfFloat => 2,
        DataType::Byte => 1,
        DataType::Binary => return None,
    };
    let dataset = Dataset {
        rows: job.doc_count,
        dimension: job.dimension,
        value_bytes,
    };
    Some((params, dataset))
}

/// The vectors the lists a search probes are taken to hold, where it does
/// not probe every list: cuVS sizes a chunk's buffer of distances by the
/// lists that hold the most.
#[derive(Debug, Clone, Copy)]
enum ProbedLists {
    /// Twice an even share of the vectors: what a build is forecast to
    /// take.
    Expected,
    /// As many as the largest lists can hold, up to every vector: what a
    /// build can take, where many vectors are alike and one list holds
    /// them.
    Largest,
}

/// Whether `chunk`'s kernel runs the slow search ([`Fitted::slow_search`]).
fn searches_slowly(chunk: &SearchChunk) -> bool {
    !chunk.kernel.fused && chunk.kernel.tables > 0
}

/// Below about this many vectors a build takes longer than one of a few
/// more: at m 16, 1,000 vectors of dimension 1,536 took 3.5 s and 5,000
/// took 2.3 s (`fixtures/grid/small-runs.json`). Builds outside the grid
/// put the step between 2,650 and 2,750 vectors; its cause in cuVS is not
/// known.
const FEW_VECTORS: f64 = 2_700.0;

/// `bytes` as the models count them.
fn as_f64(bytes: u64) -> f64 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "bytes of a few GB, exact in f64"
    )]
    let bytes = bytes as f64;
    bytes
}

/// What a process's first build takes of the device besides a later one:
/// cuVS loads its kernels and creates its library handles then, and keeps
/// them: 40 to 42 MiB more at the peak, at every size measured
/// (`fixtures/grid/first.json`).
const FIRST_BUILD_BYTES: u64 = 42 << 20;

impl Fitted {
    /// The stages' seconds for `job`, as the RTX 4070 the models were
    /// fitted on took them against LocalStack. The build's slow search is
    /// counted where these cores run it ([`Fitted::slow_search`]).
    #[must_use]
    pub fn stages(&self, job: &Job) -> Stages {
        let x = Shape::of(job);
        let (n, d, g) = (x.n, x.d, x.g);
        let chunk = self.full_chunk(job);
        let slow_search = chunk.as_ref().is_some_and(searches_slowly);
        let slow = if slow_search { n.powf(1.5) * d } else { 0.0 };
        let build = if x.binary {
            4.588_607_728_129_434e-8 * n * d
                + 1.747_052_230_000_518_3e-10 * n * g * g
                + 5.854_402_251_061_91e-14 * n * g * g * d
                + 3.934_755_753_688_982e-6 * wide(&x)
        } else if let Some(params) = x.ivf_pq.filter(BuildParams::probes_every_list) {
            let lists = f64::from(params.n_probes);
            let fused = chunk.is_some_and(|chunk| chunk.kernel.fused);
            every_list_seconds(&x, lists, fused, slow_search)
        } else {
            0.534_199_002_086_798_2
                + 2.917_167_831_044_697_5e-9 * n * d * x.build_s
                + 9.601_199_156_740_256e-12 * n.powf(1.5) * d
                + 1.180_967_603_920_240_3e-10 * n * g * g
                + 8.815_622_852_872_387e-11 * slow
                + 4.424_125_463_529_25e-6 * wide(&x)
        };
        Stages {
            download: 0.006_905_632_182_188_668 + 2.321_054_281_931_872_5e-9 * n * d * x.blob_s,
            build,
            projection: self.projection_seconds(job),
            upload: 2.081_239_079_181_345e-9 * n * d * x.file_s
                + 6.751_823_325_351_644e-9 * n * g
                + 4.825_297_812_211_012e-8 * n,
            check: Self::check_seconds(job),
        }
    }

    /// The seconds `job`'s recall check takes on the 32 threads it was
    /// timed on: its exact neighbors and its searches. 0 for a job without
    /// one.
    #[must_use]
    pub fn check_seconds(job: &Job) -> f64 {
        let check = job.recall_check;
        if !check.is_on() {
            return 0.0;
        }
        let x = Shape::of(job);
        let q = f64::from(check.queries_for(job.doc_count));
        // A value's time, a binary dimension counting bits.
        let value = match job.data_type {
            DataType::Float | DataType::HalfFloat => 4.9e-11,
            DataType::Byte => 4.5e-11,
            DataType::Binary => 3.3e-12,
        };
        value * q * x.n * x.d + 1.3e-3 * q
    }

    /// The seconds `job`'s projection takes on [`Fitted::projection_threads`]
    /// when the gate lets it through: the gate's search, layer 1 and its
    /// links. 0 for a job that does not ask.
    #[must_use]
    pub fn projection_seconds(&self, job: &Job) -> f64 {
        let Some(settings) = job.projection(self.projection_threads) else {
            return 0.0;
        };
        let x = Shape::of(job);
        let (n, d, g) = (x.n, x.d, x.g);
        let gate = 1.179e-7 * n + 1.13e-9 * n * g;
        // An m below 2 promotes none: the gate alone.
        if settings.m < 2 {
            return gate;
        }
        let effective_m = f64::from(settings.m);
        let promoted = n / effective_m;
        // No search visits more nodes than layer 1 has.
        #[expect(
            clippy::cast_precision_loss,
            reason = "efConstruction, up to usize::MAX, then held to the promoted count, so its last digits change nothing"
        )]
        let ef = (settings.ef_construction as f64).min(promoted).max(1.0);
        #[expect(clippy::cast_precision_loss, reason = "a thread count, far below 2^53")]
        let threads = self.projection_threads.get().min(8) as f64;
        let speedup = 1.0 / (0.05 + 0.95 / threads);
        let layer1 =
            7.289e-6 * promoted * (ef / 100.0) * d.sqrt() * (effective_m / 16.0).cbrt() / speedup;
        let links = 1.613e-7 * n + 5.085e-10 * n * g;
        gate + layer1 + links
    }

    /// Whether cuVS runs the IVF-PQ search that seeds the graph in its slow
    /// form: its candidates (g + 1 at the build's refinement rate of 1) are
    /// too many for the kernel that also selects them, and the kernel keeps
    /// its lookup tables (fp32, `pq_dim` x 256 entries each) in device
    /// memory, so the distances go out to device memory and come back for
    /// the selection. On the RTX 4070 that is m 32 and up from dimension
    /// 392 in L2, 385 in inner product. At d 768 a build takes 2.1 times
    /// what it takes at m 16 at 100,000 vectors, and 5.2 to 5.6 times at
    /// 1M, the most for byte vectors.
    /// Past 50,000 vectors it was measured only at d 768 and m 32, and its
    /// term is taken to hold as fitted there at other shapes.
    #[must_use]
    pub fn slow_search(&self, job: &Job) -> bool {
        self.full_chunk(job).as_ref().is_some_and(searches_slowly)
    }

    /// Whether these cores have a kernel for the IVF-PQ search that seeds
    /// `job`'s graph. Where none fits a block's shared memory, cuVS fails
    /// the build. In inner product the search keeps 8 bytes a dimension
    /// there, so with 99 KiB a block, as on an L4, L40S or A10G, it has
    /// none past 12,672 dimensions, or past 10,140 where the dimension is
    /// not a multiple of 4, which rotates to a quarter more. In L2 it
    /// keeps 4 bytes a dimension, and only a T4's 64 KiB a block fall
    /// short: from 13,109 dimensions where the dimension is not a multiple
    /// of 4. True for a binary job, which runs no such
    /// search, and for one whose parameters fail, which fails anyway.
    #[must_use]
    pub fn has_search_kernel(&self, job: &Job) -> bool {
        search_inputs(job).is_none_or(|(params, dataset)| {
            SearchPlan::new(&self.cores, &params, dataset, self.workspace).is_some()
        })
    }

    /// How cuVS batches the IVF-PQ search that seeds `job`'s graph on these
    /// cores, in the GPU's workspace: `None` for a binary
    /// job, one whose parameters fail, and one no kernel fits.
    fn search_plan(&self, job: &Job) -> Option<SearchPlan> {
        let (params, dataset) = search_inputs(job)?;
        SearchPlan::new(&self.cores, &params, dataset, self.workspace)
    }

    /// The chunk of a full batch of `job`'s search: its kernel is the one
    /// the search runs on all but a few queries.
    fn full_chunk(&self, job: &Job) -> Option<SearchChunk> {
        self.search_plan(job)?.chunks.first().copied()
    }

    /// The index file's size in bytes: the vectors unless left out, the
    /// graph, the ids and the layout's own bytes. Exact on every build the
    /// models were fitted to.
    #[must_use]
    pub fn file_bytes(job: &Job) -> f64 {
        let x = Shape::of(job);
        if x.binary {
            return 6_901.013_298_726_097
                + 1.000_002_637_373_886 * x.n * x.d * x.file_s
                + 3.998_690_043_805_443 * x.n * x.g
                + 24.212_232_411_297_077 * x.n;
        }
        6_589.814_920_593_128
            + 1.000_000_492_050_696_2 * x.n * x.d * x.file_s
            + 3.998_668_335_023_907_6 * x.n * x.g
            + 24.214_104_760_075_75 * x.n
    }

    /// The device memory the build takes at its peak, in bytes: the largest
    /// of three phases. The IVF-PQ build takes what cuVS allocates for it
    /// ([`ivf_pq_build_bytes`]), in the workspace with the room the search
    /// adds: the rotation matrix, 4 d^2 bytes for a dimension that is a
    /// multiple of 4, and the larger of the k-means' training set and the
    /// encoding of the vectors, their codes and ids with a batch of up to
    /// 65,536 of them, which the build reads from host memory a batch at a
    /// time, in their own type, as floats and rotated, halved until it fits
    /// the workspace; and as fitted, 1.3 KB a dimension and 0.018 bytes a
    /// value more. The graph's optimization takes the graph,
    /// 4 g bytes a vector, and a buffer of g ids over at most 500,000 rows,
    /// as fitted, and at least the batches cuVS prunes the graph in
    /// ([`pruning_workspace`]): 262,144 rows, two at once past that many
    /// vectors, which the fit, with no build between 250,000 and 500,000
    /// vectors, counts too few of there. Every build of the grids, float
    /// and binary, that peaks in the graph phase peaked 0.3 to 7.2 MB past
    /// that floor, which the least margin covers
    /// ([`DEVICE_MARGIN_LEAST`]).
    /// The IVF-PQ search between them takes the index the build made
    /// ([`ivf_pq_index_bytes`]) and the most its batches take of the
    /// workspace as cuVS plans them on this GPU's cores
    /// ([`SearchPlan::expected`]): its rows' arrays, an outer batch's
    /// queries and the chunk of queries that takes the most, with its
    /// buffer of candidates, the lookup tables the cores keep in device
    /// memory and its selection's buffers; and as fitted, terms for the
    /// dimension, the largest chunk's queries and their lists, and a
    /// selection the kernel leaves to a pass of its own. Where the search
    /// probes 5 lists, it counts them as holding twice an even share of
    /// the vectors;
    /// [`Fitted::device_bytes_needed_once_built`] counts what the largest
    /// can hold. The dataset is never on the device whole. What cuVS
    /// allocates and the graph are floors the fitted terms only add to. The
    /// search is the peak of many builds that probe every list, which its
    /// terms were fitted to, and of some past 50,000 vectors, of small
    /// dimension or with large tables. For a binary
    /// build, the dataset and the larger of NN-descent's phase (a copy of
    /// the dataset and its graph) and the graph's optimization (the graph
    /// and a buffer of g ids over at most 520,000 rows, at least the
    /// pruning's batches), again on floors.
    #[must_use]
    pub fn device_peak_bytes(&self, job: &Job) -> f64 {
        self.device_bytes(job, ProbedLists::Expected)
    }

    /// The device memory the build takes at its peak, in bytes, with the
    /// lists its search probes holding as many vectors as `lists` says.
    fn device_bytes(&self, job: &Job, lists: ProbedLists) -> f64 {
        let x = Shape::of(job);
        let (n, d, g) = (x.n, x.d, x.g);
        if x.binary {
            let dataset = n * d * x.s;
            let nn_descent = dataset + 4.0 * n * g + 5_701_632.0;
            let graph = (4.0 * n * g
                + 5_741_063.172_462_075
                + 0.001_685_952_471_530_249_9 * n * g
                + 4.139_523_539_509_295 * n.min(520_000.0) * g)
                .max(4.0 * n * g + pruning(job));
            return dataset + nn_descent.max(graph);
        }
        let inputs = search_inputs(job);
        let plan = self.search_plan(job);
        // The IVF-PQ build batches in the workspace with the room the search
        // adds to it.
        let room = plan.as_ref().map_or(0, |plan| plan.added_workspace);
        let ivf_pq = inputs.map_or(0.0, |(params, dataset)| {
            as_f64(ivf_pq_build_bytes(
                &params,
                dataset,
                self.workspace.saturating_add(room),
            ))
        }) + 1_255.430_138_504_841_1 * d
            + 0.017_921_858_775_233_19 * n * d;
        let graph = (4.0 * n * g
            + 0.060_478_834_177_069_97 * n * g
            + 4.198_149_930_919_303 * n.min(500_000.0) * g)
            .max(4.0 * n * g + pruning(job));
        let peak = ivf_pq.max(graph);
        let (Some((params, dataset)), Some(plan)) = (inputs, plan) else {
            return peak;
        };
        // The chunk of the most queries: the only one, or a full batch's.
        let Some(largest) = plan.chunks.iter().max_by_key(|chunk| chunk.queries) else {
            return peak;
        };
        let uneven = match lists {
            ProbedLists::Expected => 0,
            ProbedLists::Largest => plan.uneven_lists,
        };
        let queries = f64::from(largest.queries);
        let unfused = if largest.kernel.fused { 0.0 } else { 1.0 };
        peak.max(
            as_f64(ivf_pq_index_bytes(&params, dataset))
                + as_f64(plan.expected)
                + as_f64(plan.outside_workspace)
                + as_f64(uneven)
                + 5_784.410_308_536_342 * d
                + 1_989.470_624_220_967_2 * queries
                + 6.563_182_194_493_72 * queries * f64::from(params.n_probes)
                + 4_626_345.783_297_174 * unfused,
        )
    }

    /// The device memory to have free for `job`'s build, in bytes, when
    /// the process may not have built a graph yet: what it needs once one
    /// is built ([`Fitted::device_bytes_needed_once_built`]), and what the
    /// build takes besides if it is the process's first, which the forecast
    /// does not know.
    #[must_use]
    pub fn device_bytes_needed(&self, job: &Job) -> u64 {
        self.device_bytes_needed_once_built(job)
            .saturating_add(FIRST_BUILD_BYTES)
    }

    /// The device memory to have free for `job`'s build once the process
    /// has built a graph, in bytes: its peak and a margin of
    /// [`DEVICE_MARGIN`], at least [`DEVICE_MARGIN_LEAST`]. What the first
    /// build loaded the process keeps, so the free memory read since is
    /// already less by it.
    ///
    /// The peak here is the most the build can take, not the forecast of
    /// [`Fitted::device_peak_bytes`]. Past 50,000 vectors the search
    /// probes 5 lists, and from m 32, where its kernel does not select the
    /// candidates, cuVS sizes its buffer of distances by the 5 lists that
    /// hold the most. Vectors alike all fall in one list: 100,000 vectors
    /// of dimension 128 at m 32 peaked at 104 MB, at 402 MB with a fifth of
    /// them copies of one, and at 897 MB with half. So the lists are
    /// counted at the most they can hold ([`SearchPlan::uneven_lists`]).
    ///
    /// cuVS halves a chunk until that buffer fits the search's share of
    /// the workspace, 40% of it and at most 1 GiB, so from m 32 the count
    /// adds about that share at most: 0.86 GB on the RTX 4070, and up to
    /// 1 GiB from m 256, where the pruning's room enlarges the workspace
    /// and the graph phase takes several times more. From m 64 it adds a
    /// little more, where a radix selection buffers more of longer lists.
    /// Below m 32 it adds only for a last chunk of 1 to 3 queries, too few
    /// for the kernel to select from, whose buffer then holds every vector
    /// of its lists: about 1 GB near 100 million vectors, which puts the
    /// peak counted up to 0.75 GB past the forecast at m 1, 0.51 GB at m 2,
    /// 0.27 GB at m 3 and 0.03 GB at m 4, and not at all from m 5, where
    /// the graph phase takes more.
    #[must_use]
    pub fn device_bytes_needed_once_built(&self, job: &Job) -> u64 {
        let most = self.device_bytes(job, ProbedLists::Largest);
        let needed = (most * (1.0 + DEVICE_MARGIN)).max(most + DEVICE_MARGIN_LEAST);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a positive number of bytes, saturating past u64::MAX"
        )]
        let bytes = needed.ceil() as u64;
        bytes
    }

    /// The seconds a data node takes to build `job`'s graph itself on
    /// `threads`: `None` where the request's m is past 16, the one m every
    /// build it is fitted to was measured at. The build here takes longer
    /// at a wider graph, and so does an HNSW build on the data node, by an
    /// amount no one has measured.
    #[must_use]
    pub fn cpu_seconds(job: &Job, threads: CpuThreads) -> Option<f64> {
        if job.m > CPU_MEASURED_M {
            return None;
        }
        Some(Self::cpu_seconds_at_m_16(&Shape::of(job), threads))
    }

    /// The seconds of a data node's build as its fits say them.
    fn cpu_seconds_at_m_16(x: &Shape, threads: CpuThreads) -> f64 {
        let n_log_n = x.n * x.n.max(1.0).log2();
        if x.binary {
            return match threads {
                CpuThreads::One => {
                    2.562_140_325_441_633_3e-6 * n_log_n
                        + 3.325_921_398_800_654_3e-9 * n_log_n * x.d
                }
                CpuThreads::Four => {
                    7.079_431_515_444_463e-7 * n_log_n + 8.526_998_939_344_604e-10 * n_log_n * x.d
                }
            };
        }
        match threads {
            CpuThreads::One => {
                3.236_285_214_401_488_3e-6 * n_log_n + 2.013_133_437_965_566e-8 * n_log_n * x.d
            }
            CpuThreads::Four => {
                7.841_646_090_633_018e-7 * n_log_n + 5.601_684_767_440_988e-9 * n_log_n * x.d
            }
        }
    }
}

/// The share of what a build is modeled to take of device memory at most
/// that is kept free besides. The models are under by at most 0.8% on their
/// grids (float, fp16 and byte) and 1.2% (binary). On builds of at most
/// 50,000 vectors, m 4 to 256, they are under by at most 7.8 MB and 7.9%
/// (4.3 MB of 55 MB): at most 6.4 MB where they forecast less than 200
/// MB, and at most 2.2% from there, where 6% is more than
/// [`DEVICE_MARGIN_LEAST`]. Past the grids' dimensions, on
/// 12 builds of dimension 2,048 to 16,000 (`fixtures/grid/wide-runs.json`),
/// they are under by at most 1.8%, 59 MB of 3.3 GB at 42,000 vectors of
/// dimension 16,000. The margin stays the 6% it was when the float model
/// was under by up to 2.7%, for GPUs and sizes no grid has measured, and
/// for allocations a measurement can miss, as the 5 ms samples missed the
/// briefest builds' peaks (`fixtures/grid/tight.json`). For a small build
/// the margin is at least [`DEVICE_MARGIN_LEAST`].
pub const DEVICE_MARGIN: f64 = 0.06;

/// The least margin kept free past what a build is modeled to take, in
/// bytes. Where the graph and its pruning set a build's peak, the builds
/// measured took 0.3 to 7.2 MB past them, and past 6% on two small builds
/// outside the grids: 262,145 vectors of dimension 8 at m 4, whose 51.4
/// MB counted and 6% asked 54.5 MB, peaked past that, and 300,000 at m 2
/// peaked past the 29.2 MB asked. The builds of at most 50,000 vectors
/// that are forecast less than 200 MB peaked up to 6.4 MB past the
/// forecast (`fixtures/grid/small-runs.json`, `small-m.json`,
/// `small-m-runs.json`), and a peak is read in steps of 2 MiB: 12 MB keep
/// at least 5.6 MB past each of them.
pub const DEVICE_MARGIN_LEAST: f64 = 12_000_000.0;

#[cfg(test)]
pub(crate) mod tests {
    use knn_gpu::{Capability, Cores};

    use super::Fitted;
    use crate::job::tests::job;
    use crate::{DataType, RecallCheck};

    /// The SXM H100's cores.
    pub(crate) const H100: Cores = Cores {
        count: 132,
        threads: 2_048,
        blocks: 32,
        shared_memory: 233_472,
        shared_memory_per_block: 232_448,
        reserved_per_block: 1_024,
        capability: Capability { major: 9, minor: 0 },
    };

    /// The RTX 4070's own workspace: a quarter of the 8,585,216,000 bytes
    /// CUDA reports of it, a little over 1 MiB under 2 GiB.
    pub(crate) const LAPTOP_WORKSPACE: u64 = 2_146_304_000;

    #[test]
    fn times_the_recall_check_as_measured() {
        let mut cohere = job("bucket", 1_000_000, 768);
        assert!(Fitted::check_seconds(&cohere).abs() < f64::EPSILON, "off");
        cohere.recall_check = RecallCheck {
            queries: 100,
            ..RecallCheck::default()
        };
        // Measured in the service, at 100 queries over 1M vectors: 3.83 s
        // for cohere-768 as float, 3.74 s as half_float, 3.57 s as byte,
        // 0.39 s as binary, and 4.90 s for gist-960.
        let within = |job: &crate::Job, measured: f64| {
            let modeled = Fitted::check_seconds(job);
            assert!(
                (modeled / measured - 1.0).abs() < 0.05,
                "{:?}: {modeled} for {measured}",
                job.data_type
            );
        };
        within(&cohere, 3.83);
        let stages = Fitted::default().stages(&cohere);
        assert!((stages.check - Fitted::check_seconds(&cohere)).abs() < f64::EPSILON);
        let mut gist = job("bucket", 1_000_000, 960);
        gist.recall_check = cohere.recall_check;
        within(&gist, 4.90);
        cohere.data_type = DataType::HalfFloat;
        within(&cohere, 3.74);
        cohere.data_type = DataType::Byte;
        within(&cohere, 3.57);
        cohere.data_type = DataType::Binary;
        within(&cohere, 0.39);
        // No more queries than vectors.
        cohere.doc_count = 50;
        cohere.data_type = DataType::Float;
        let fifty = Fitted::check_seconds(&cohere);
        cohere.recall_check.queries = 50;
        assert!((Fitted::check_seconds(&cohere) - fifty).abs() < f64::EPSILON);
    }
}
