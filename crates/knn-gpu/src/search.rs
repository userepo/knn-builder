//! The IVF-PQ search that seeds a float build's graph, as cuVS 26.08
//! batches it, and the workspace it takes.
//!
//! cuVS's CAGRA build searches its own vectors through the IVF-PQ index it
//! built (`build_knn_graph`), a batch of rows at a time, read from host
//! memory. The search (`ivf_pq::search`) splits each batch again: into
//! outer batches, whose queries it rotates and matches to the lists they
//! probe, and those into chunks, each searched by one launch of the kernel
//! [`Cores::search_kernel`] chooses, its candidates then selected. cuVS
//! sizes every batch by the workspace, the device memory RAFT lets it take
//! for its temporaries: the build takes its rows' arrays from it, and the
//! search plans its batches to fit 40% of what is left, at most 1 GiB
//! each. That plan leaves out the kernel's lookup tables where they go to
//! device memory, and the selection's own buffers, which can take the
//! search past the workspace's limit, and cuVS then fails the build.
//! [`SearchPlan`] repeats the batching and counts what each batch takes,
//! and finds the room a build must add to its workspace for its batches to
//! fit, however many vectors the largest lists hold; cuVS plans
//! larger batches in a larger workspace, so the room is planned again in
//! each larger one until they fit.
//!
//! The pruning of the graph after the search takes from the workspace too
//! ([`pruning_workspace`]), and that, at a wide graph, can be more than
//! the search takes: the room holds it as well, for a float build here
//! and for a binary one in [`pruning_room`].

use crate::cores::coresidency;
use crate::ivf_pq::rotated_dimension;
use crate::{BuildParams, Cores, Kernel};

/// The vectors of a float build, as the search that seeds its graph reads
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dataset {
    /// How many there are.
    pub rows: u32,
    /// Their dimension.
    pub dimension: u32,
    /// The bytes of one value on the device: 4 for fp32, 2 for fp16, 1 for
    /// int8.
    pub value_bytes: u32,
}

/// How cuVS batches the search that seeds a float build's graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchPlan {
    /// The rows the build reads from host memory and searches at a time:
    /// 4,096, or where the workspace holds their arrays fewer than five
    /// times, 4,096 times the whole times it holds them over five (819,
    /// 1,638, 2,457 or 3,276); where it holds them less than once, cuVS
    /// keeps 4,096 and takes their arrays from outside the workspace
    /// ([`SearchPlan::outside_workspace`]).
    pub rows: u32,
    /// The candidates the search keeps for each row (`gpu_top_k`): one more
    /// than the graph's degree, at most the build's rows.
    pub candidates: u32,
    /// Each size of chunk the search kernel runs on, once. The first is a
    /// full batch's; a smaller last batch, searched whole where a full one
    /// is halved, can make a larger one.
    pub chunks: Vec<SearchChunk>,
    /// The bytes the build adds to its workspace for every batch of its
    /// search, and the pruning of its graph after it, to fit.
    pub added_workspace: u64,
    /// The most the search or the pruning takes of the workspace with its
    /// room, in bytes: at most that workspace, and all of it where the
    /// room is used to the byte.
    pub taken: u64,
    /// The most the search takes of the workspace with its room, in bytes,
    /// with the lists it probes holding as many vectors as
    /// [`SearchPlan::chunks`] counts: its rows' arrays, an outer batch's
    /// and the most a chunk takes.
    pub expected: u64,
    /// The bytes of the rows' arrays cuVS takes from device memory outside
    /// the workspace, where the workspace does not hold them once; none
    /// otherwise.
    pub outside_workspace: u64,
    /// The bytes more the search takes of the workspace at its most,
    /// however many vectors the largest lists hold, than with the lists as
    /// [`SearchPlan::chunks`] counts them; none where every list is probed.
    pub uneven_lists: u64,
}

/// A chunk of queries: one launch of the search kernel, and the selection
/// of each query's candidates after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchChunk {
    /// Its queries.
    pub queries: u32,
    /// The kernel cuVS runs on them, and the device memory its lookup
    /// tables take.
    pub kernel: Kernel,
    /// The bytes of the buffer the kernel writes their candidates to: where
    /// it selects them, a distance and an id for each of k candidates in
    /// each list probed, else a distance for each vector in those lists.
    pub buffer: u64,
    /// The bytes the selection of each query's candidates from the buffer
    /// takes besides: a radix selection's buffers past 256 candidates, else
    /// a warp sort's.
    pub selection: u64,
}

impl SearchPlan {
    /// The most workspace a build plans its batches by, in bytes.
    ///
    /// RAFT's default is a quarter of the device's memory, and cuVS sizes
    /// the search's batches by it, so a larger GPU would batch, and take
    /// device memory, otherwise than the 8 GB GPU the service's cost models
    /// were fitted on, whose quarter is about this.
    pub const MOST_WORKSPACE: u64 = 2 << 30;

    /// The plan for searching `dataset` with `params` on `cores`, with a
    /// workspace of `workspace` bytes and the room the build adds to it.
    ///
    /// The room is what the search would take past `workspace`, batched as
    /// cuVS batches it in a workspace that much larger, in whole MiB; none
    /// where the search fits. It is at least what the pruning of the graph
    /// takes past `workspace` ([`pruning_workspace`]), and the search is
    /// then batched in the larger workspace. Where not every list is
    /// probed, the room holds the search however many vectors the probed
    /// lists hold, from an even share of them to all: a k-means can leave
    /// some lists far larger or smaller than the rest, and cuVS sizes each
    /// query's buffer by the lists that hold the most, as many of them as a
    /// query probes, whichever it probes, and its chunks of queries by that
    /// buffer. The plan's chunks count the lists as expected, twice an
    /// average list's share each; [`SearchPlan::uneven_lists`] is what the
    /// largest add.
    ///
    /// `None` where no kernel fits a chunk ([`Cores::search_kernel`]), so
    /// cuVS fails the build, and for a dataset of no rows or dimensions.
    #[must_use]
    pub fn new(
        cores: &Cores,
        params: &BuildParams,
        dataset: Dataset,
        workspace: u64,
    ) -> Option<Self> {
        let search = Search::new(params, dataset)?;
        let pruning = pruning_workspace(dataset.rows, params.graph_degree);
        let mut room = steps_past(pruning, workspace)?;
        // Each round adds at least a step to the room, and no batch grows
        // past what an unlimited workspace allows, so the rounds end.
        loop {
            let limit = workspace.checked_add(room)?;
            let peak = search.most(cores, limit)?;
            if peak <= limit {
                let planned = search.planned(limit);
                let expected = search.peak(cores, limit, search.samples, search.samples)?;
                return Some(Self {
                    rows: u32::try_from(planned.rows).ok()?,
                    candidates: search.k,
                    chunks: search.chunks(cores, limit)?,
                    added_workspace: room,
                    taken: peak.max(pruning),
                    expected,
                    outside_workspace: planned.outside,
                    uneven_lists: peak.saturating_sub(expected),
                });
            }
            room = steps_past(peak, workspace)?;
        }
    }
}

/// The workspace cuVS takes, in bytes, to prune a graph of `rows` vectors
/// to `degree` neighbors and merge in its reverse edges (`optimize`): the
/// pruned graph a batch of rows at a time, two batches where prefetching
/// the next, and a count of reverse edges for every vector. The degree is
/// lowered to one less than the vectors where they cannot supply it, as
/// cuVS lowers it. With the guarantee of a connected graph, which neither
/// build asks for, the merge would take about as much again.
#[must_use]
pub fn pruning_workspace(rows: u32, degree: u32) -> u64 {
    let degree = degree.min(rows.saturating_sub(1)).max(1);
    let rows = u64::from(rows);
    let batch = rows.min(PRUNED_ROWS);
    let batches = if rows > batch { 2 } else { 1 };
    allocated(4 * rows) + batches * allocated(4 * batch * u64::from(degree))
}

/// The room a binary build of `rows` vectors, its graph pruned to
/// `degree` neighbors, adds to a workspace of `workspace` bytes: what the
/// pruning takes past it ([`pruning_workspace`]), in whole MiB; none where
/// it fits.
#[must_use]
pub fn pruning_room(rows: u32, degree: u32, workspace: u64) -> u64 {
    // Past u64::MAX, which no u32 count of rows and degree reaches, the
    // shim saturates the workspace it adds this to.
    steps_past(pruning_workspace(rows, degree), workspace).unwrap_or(u64::MAX)
}

/// `taken` past `workspace` in whole steps of [`ROOM_STEP`]: 0 where it
/// fits.
fn steps_past(taken: u64, workspace: u64) -> Option<u64> {
    taken
        .saturating_sub(workspace)
        .checked_next_multiple_of(ROOM_STEP)
}

/// The rows cuVS prunes a graph by at a time (`kOptimizeBatchSize`).
const PRUNED_ROWS: u64 = 1 << 18;

/// The queries cuVS searches at once at most (`max_internal_batch_size`),
/// as Faiss sets it, and the rows the build reads at a time by default.
const QUERIES: u64 = 4_096;

/// The times over the build has its workspace hold its rows' arrays
/// (`kMinWorkspaceRatio`), lowering the rows where it would not.
const ROWS_RATIO: u64 = 5;

/// The fewest rows the build lowers its batch to (`kMinLargeBatchSize`).
const FEWEST_ROWS: u64 = 512;

/// The share of the free workspace the search plans its outer batches by,
/// and its chunks' buffers, in percent.
const PLANNED_PERCENT: u64 = 40;

/// The most workspace the search plans either to take, in bytes.
const MOST_PLANNED: u64 = 1 << 30;

/// The unit RAFT's workspace counts each allocation in, in bytes
/// (`rmm::CUDA_ALLOCATION_ALIGNMENT`).
const ALLOCATION_UNIT: u64 = 256;

/// The unit cuVS rounds the vectors a query's probed lists hold up to
/// (`max_samples`).
const SAMPLES_UNIT: u64 = 128;

/// The most candidates RAFT's warp sort selects (`kMaxCapacity`); for more,
/// cuVS's selection takes RAFT's radix selection.
const WARP_SORT_K: u64 = 256;

/// The threads of a block of RAFT's radix selection.
const RADIX_BLOCK: u64 = 512;

/// The longest row RAFT's radix selection runs one block a row on.
const RADIX_ROW: u64 = 32 * RADIX_BLOCK;

/// The bytes of the counters RAFT's radix selection keeps for a row where
/// it runs several blocks on it (its `Counter`): five parts, each aligned
/// to 128 bytes, so that blocks counting at once do not share a cache line.
const RADIX_COUNTERS: u64 = 5 * 128;

/// The step the room grows by, in bytes. Larger steps settle the room in
/// fewer rounds and add more than it needs; a MiB is a small share of any
/// room a search needs.
const ROOM_STEP: u64 = 1 << 20;

/// The build's sizes as the search takes them.
#[derive(Debug, Clone, Copy)]
struct Search {
    params: BuildParams,
    dimension: u32,
    vectors: u64,
    value_bytes: u64,
    lists: u64,
    probes: u32,
    /// The candidates the search keeps (`gpu_top_k`).
    k: u32,
    /// The candidates the build keeps of them (`top_k`): one more than the
    /// degree, the vector itself among them, at most the vectors, to which
    /// cuVS lowers a degree they cannot supply.
    top_k: u64,
    /// The dimensions of a rotated vector.
    rotated: u64,
    /// The dimension and one more for the norm of a list's center, padded
    /// to 8 (`dim_ext`).
    extended: u64,
    /// The vectors a query's probed lists hold, as expected.
    samples: u64,
}

/// What cuVS plans the search by in one workspace.
#[derive(Debug, Clone, Copy)]
struct Planned {
    /// The rows it searches at a time.
    rows: u64,
    /// The bytes of their arrays in the workspace.
    arrays: u64,
    /// The bytes of their arrays outside it.
    outside: u64,
    /// The share of the rest it plans its outer batches and its chunks'
    /// buffers by.
    share: u64,
}

/// The outer batches of a batch of rows.
#[derive(Debug, Clone, Copy)]
struct Outer {
    /// The queries of each.
    queries: u64,
    /// The bytes their arrays keep throughout: each query, with the norm's
    /// dimension, rotated, and its lists.
    arrays: u64,
    /// The most the matching of an outer batch's queries to their lists
    /// takes besides: their distances to every list and the probed ones'.
    matching: u64,
}

impl Search {
    fn new(params: &BuildParams, dataset: Dataset) -> Option<Self> {
        if dataset.rows == 0 || dataset.dimension == 0 {
            return None;
        }
        let vectors = u64::from(dataset.rows);
        let lists = params.n_lists.max(1);
        let probes = params.n_probes.min(lists);
        let sampled = if probes >= lists {
            vectors
        } else {
            (2 * vectors * u64::from(probes))
                .div_ceil(u64::from(lists))
                .min(vectors)
        };
        Some(Self {
            params: *params,
            dimension: dataset.dimension,
            vectors,
            value_bytes: u64::from(dataset.value_bytes),
            lists: u64::from(lists),
            probes,
            k: candidates(
                params.graph_degree,
                dataset.rows,
                BuildParams::REFINEMENT_RATE,
            ),
            top_k: (u64::from(params.graph_degree) + 1).min(u64::from(dataset.rows)),
            rotated: rotated_dimension(params.pq_dim, dataset.dimension),
            extended: (u64::from(dataset.dimension) + 1).next_multiple_of(8),
            samples: sampled.next_multiple_of(SAMPLES_UNIT),
        })
    }

    /// Each size of chunk cuVS searches in a workspace of `limit` bytes,
    /// once, with the lists a query probes holding as many vectors as
    /// expected.
    fn chunks(&self, cores: &Cores, limit: u64) -> Option<Vec<SearchChunk>> {
        let planned = self.planned(limit);
        let mut chunks: Vec<SearchChunk> = Vec::new();
        // The search of a full batch of rows, then of the rest.
        for queries in parts(self.vectors, planned.rows) {
            let outer = self.outer(cores, queries, planned.share);
            let fine = self.chunk_queries(cores, outer.queries, planned.share, self.samples);
            for batch in parts(queries, outer.queries) {
                for queries in parts(batch, fine) {
                    let kernel = self.kernel(cores, queries)?;
                    let (chunk, _) = self.chunk(cores, queries, kernel, self.samples)?;
                    if chunks.iter().all(|seen| seen.queries != chunk.queries) {
                        chunks.push(chunk);
                    }
                }
            }
        }
        Some(chunks)
    }

    /// The most of a workspace of `limit` bytes the search takes, however
    /// many vectors the largest lists hold (`max_samples`: those of as many
    /// of the largest as a query probes): where not every list is probed,
    /// from an even share of the vectors to all of them.
    fn most(&self, cores: &Cores, limit: u64) -> Option<u64> {
        let fewest = (self.vectors * u64::from(self.probes))
            .div_ceil(self.lists)
            .next_multiple_of(SAMPLES_UNIT);
        let all = self.vectors.next_multiple_of(SAMPLES_UNIT);
        self.peak(cores, limit, fewest, all)
    }

    /// The most of a workspace of `limit` bytes the search takes with the
    /// lists a query probes holding `fewest` to `most` vectors, multiples
    /// of 128. With fewer, cuVS searches larger chunks; with more, each
    /// query's buffer is larger. So for each size of chunk cuVS can choose,
    /// the most vectors it chooses it with, and fewer where the selection
    /// takes more with them ([`radix_lengths`]).
    fn peak(&self, cores: &Cores, limit: u64, fewest: u64, most: u64) -> Option<u64> {
        let planned = self.planned(limit);
        let mut peak = 0;
        for queries in parts(self.vectors, planned.rows) {
            let outer = self.outer(cores, queries, planned.share);
            let mut largest = outer.matching;
            let mut samples = fewest;
            while samples <= most {
                let (fine, last) =
                    self.same_chunks(cores, outer.queries, planned.share, samples, most);
                for batch in parts(queries, outer.queries) {
                    for queries in parts(batch, fine) {
                        let kernel = self.kernel(cores, queries)?;
                        let lengths = if kernel.fused {
                            None
                        } else {
                            Some(radix_lengths(
                                cores,
                                queries,
                                u64::from(self.k),
                                samples,
                                last,
                            ))
                        };
                        for held in lengths.into_iter().flatten().chain([last]) {
                            let (_, taken) = self.chunk(cores, queries, kernel, held)?;
                            largest = largest.max(taken);
                        }
                    }
                }
                samples = last + SAMPLES_UNIT;
            }
            peak = peak.max(outer.arrays + largest);
        }
        Some(planned.arrays + peak)
    }

    /// The queries of the chunks cuVS splits an outer batch of `outer` into
    /// with the probed lists holding `samples` vectors, and the most, up to
    /// `most`, it splits it so with.
    fn same_chunks(
        &self,
        cores: &Cores,
        outer: u64,
        share: u64,
        samples: u64,
        most: u64,
    ) -> (u64, u64) {
        let fine = self.chunk_queries(cores, outer, share, samples);
        // A size of chunk holds for one run of counts of vectors: with
        // more, cuVS halves the chunk, or moves once to a larger one whose
        // kernel selects the candidates, and never back. So the most that
        // keep it, by halves.
        let (mut low, mut high) = (samples / SAMPLES_UNIT, most / SAMPLES_UNIT);
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            if self.chunk_queries(cores, outer, share, middle * SAMPLES_UNIT) == fine {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        (fine, low * SAMPLES_UNIT)
    }

    /// What cuVS plans the search by in a workspace of `limit` bytes: the
    /// rows, and 40% of what their arrays leave free, at most 1 GiB.
    fn planned(&self, limit: u64) -> Planned {
        let (rows, arrays, outside) = self.rows(limit);
        let free = limit.saturating_sub(arrays);
        let share = (free.saturating_mul(PLANNED_PERCENT) / 100).min(MOST_PLANNED);
        Planned {
            rows,
            arrays,
            outside,
            share,
        }
    }

    /// A batch of `queries` rows' outer batches, as many queries each as
    /// `share` holds the arrays of.
    fn outer(&self, cores: &Cores, queries: u64, share: u64) -> Outer {
        let probes = u64::from(self.probes);
        let kept = 4 * (self.extended + self.rotated + probes);
        let per_query = kept + 4 * (self.lists + probes);
        let outer = (share / per_query).min(queries).max(1);
        let matching = parts(queries, outer)
            .map(|batch| {
                allocated(4 * batch * self.lists)
                    + allocated(4 * batch * probes)
                    + selection(cores, batch, self.lists, probes)
            })
            .max()
            .unwrap_or(0);
        Outer {
            queries: outer,
            arrays: allocated(4 * outer * self.extended)
                + allocated(4 * outer * self.rotated)
                + allocated(4 * outer * probes),
            matching,
        }
    }

    /// The rows the build searches at a time (`max_queries`), and the bytes
    /// their arrays take, the candidates' ids and distances and the rows
    /// themselves, read from host memory: in the workspace `limit`, and
    /// outside it. Where the workspace would not hold them five times
    /// over, 4,096 rows times a fifth of the whole times it would; where
    /// it would not hold them once, 4,096 rows whose arrays cuVS takes from
    /// device memory outside the workspace (its large workspace).
    fn rows(&self, limit: u64) -> (u64, u64, u64) {
        let k = u64::from(self.k);
        let row_bytes = self.value_bytes * u64::from(self.dimension) + 12 * k + 12 * self.top_k;
        let ratio = limit / (QUERIES * row_bytes);
        let fewer = QUERIES * ratio.min(ROWS_RATIO) / ROWS_RATIO;
        let rows = if fewer < FEWEST_ROWS { QUERIES } else { fewer };
        let arrays = allocated(4 * rows * k)
            + allocated(8 * rows * k)
            + allocated(4 * rows * self.top_k)
            + allocated(8 * rows * self.top_k)
            + allocated(rows.min(self.vectors) * u64::from(self.dimension) * self.value_bytes);
        if fewer < FEWEST_ROWS {
            (rows, 0, arrays)
        } else {
            (rows, arrays, 0)
        }
    }

    /// The queries of a chunk, for an outer batch of `outer` with the
    /// probed lists holding `samples` vectors (`get_max_fine_batch_size`):
    /// fewer where two blocks for each core are filled better so, then,
    /// where the buffers cuVS plans for exceed `share`, halved from a power
    /// of two until they fit.
    fn chunk_queries(&self, cores: &Cores, outer: u64, share: u64, samples: u64) -> u64 {
        let mut queries = outer;
        let blocks = 2 * u64::from(cores.count);
        let per_batch = blocks / outer;
        let filled = share_of(per_batch * outer, blocks);
        if per_batch > 1 || (per_batch == 1 && f64::from(filled) < 0.6) {
            let fewer = blocks / (per_batch + 1);
            if filled < share_of((per_batch + 1) * fewer, blocks) {
                queries = fewer;
            }
        }
        let probes = u64::from(self.probes);
        let k = u64::from(self.k);
        let planned = |queries: u64| {
            let buffer = if self.fuses(queries) {
                12 * k * probes
            } else {
                4 * samples
            };
            queries * (32 * probes + buffer)
        };
        if planned(queries) <= share {
            return queries;
        }
        let mut smaller = queries.next_power_of_two();
        while smaller > 1 && planned(smaller) > share {
            smaller /= 2;
        }
        smaller
    }

    /// Whether the kernel selects the candidates of a chunk of `queries`
    /// (`is_local_topk_feasible`).
    fn fuses(&self, queries: u64) -> bool {
        self.k <= Cores::FUSED_TOP_K && queries * u64::from(self.probes) > 16
    }

    /// The kernel cuVS runs on a chunk of `queries`.
    fn kernel(&self, cores: &Cores, queries: u64) -> Option<Kernel> {
        cores.search_kernel(
            &self.params,
            self.dimension,
            u32::try_from(queries).ok()?,
            self.k,
        )
    }

    /// The chunk of `queries` searched by `kernel`, with the probed lists
    /// holding `samples` vectors, and the most of the workspace it takes at
    /// once (`ivfpq_search_worker`).
    fn chunk(
        &self,
        cores: &Cores,
        queries: u64,
        kernel: Kernel,
        samples: u64,
    ) -> Option<(SearchChunk, u64)> {
        let probes = u64::from(self.probes);
        let k = u64::from(self.k);
        let (length, buffer) = if kernel.fused {
            let length = probes * k;
            (length, 2 * allocated(4 * queries * length))
        } else {
            (samples, allocated(4 * queries * samples))
        };
        let selection = selection(cores, queries, length, k);
        let pairs = queries * probes;
        let ids = allocated(4 * pairs);
        let results = allocated(4 * queries * k);
        // The vectors each query sees, the lists' positions of its
        // candidates, the buffer and the selected ids.
        let held = allocated(4 * queries) + ids + buffer + results;
        let (sorted, sorting) = if coresidency(
            u32::try_from(self.lists).ok()?,
            self.probes,
            u32::try_from(queries).ok()?,
        ) > 1
        {
            // The pairs sorted by list, kept; while they sort, the pairs
            // and their lists, and cub's radix sort's scratch: a second
            // copy of the pairs, 8 bytes each, and its passes' counts, a
            // fifth of a byte a pair and 10 KiB as measured on compute
            // capability 8.9, counted as a byte a pair and 64 KiB.
            let scratch = allocated(9 * pairs + (64 << 10));
            (ids, held + ids + 2 * ids + scratch)
        } else {
            (0, held)
        };
        // The tables, the fused kernel's kth distances, the selected
        // distances and the selection's own.
        let selecting = held
            + sorted
            + allocated(kernel.tables)
            + if kernel.fused {
                allocated(4 * queries)
            } else {
                0
            }
            + results
            + selection;
        let chunk = SearchChunk {
            queries: u32::try_from(queries).ok()?,
            kernel,
            buffer,
            selection,
        };
        Some((chunk, sorting.max(selecting)))
    }
}

/// The parts cuVS splits `total` into, `size` at most each: a full one,
/// then the rest where there is one.
fn parts(total: u64, size: u64) -> impl Iterator<Item = u64> {
    let full = total.min(size);
    let rest = if total > size {
        total.checked_rem(size).unwrap_or(0)
    } else {
        0
    };
    [full, rest].into_iter().filter(|&part| part > 0)
}

/// The candidates the search that seeds a graph of `degree` over `rows`
/// vectors keeps at `refinement_rate`, as cuVS's CAGRA build counts them
/// (`gpu_top_k`): the degree times the rate, truncated, at least one more
/// than the degree, at most the vectors.
fn candidates(degree: u32, rows: u32, refinement_rate: f32) -> u32 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "truncated as cuVS truncates it; a degree times a rate of a few is far below u32::MAX"
    )]
    let refined = (f64::from(degree) * f64::from(refinement_rate)) as u32;
    refined.max(degree.saturating_add(1)).min(rows)
}

/// `bytes` as RAFT's workspace counts an allocation of them.
fn allocated(bytes: u64) -> u64 {
    bytes.next_multiple_of(ALLOCATION_UNIT)
}

/// `part` over `whole`, as cuVS divides them, in single precision.
#[expect(
    clippy::cast_precision_loss,
    reason = "converted as cuVS converts them, rounding alike; counts of blocks, exact in f32"
)]
fn share_of(part: u64, whole: u64) -> f32 {
    part as f32 / whole as f32
}

/// The bytes RAFT's selection of `k` of `length` values in each of `rows`
/// rows takes besides its input and output.
///
/// Up to 256 a warp sort, whose blocks over a row each keep k values and
/// ids, as many blocks as the GPU runs at once for a few rows, one for
/// many. Past 256 a radix selection of 11 bits a pass, in blocks of 512
/// threads, which buffers a 32nd of a row, rounded down to 64 values, as
/// two pairs of a value and an id (`calc_buf_len`): one block a row for
/// as many rows as fill the cores ten times over, or, for a row of more
/// than 16,384 values, several blocks a row on fewer rows at a time, with
/// counters of 640 bytes and 2,048 counts of 4 bytes for each row;
/// whichever takes more is counted. A core is counted as running as many
/// blocks of 512 threads as its threads allow, the most the CUDA runtime
/// can find it runs.
fn selection(cores: &Cores, rows: u64, length: u64, k: u64) -> u64 {
    if k <= WARP_SORT_K {
        let most = rows.max(u64::from(cores.count) * u64::from(cores.blocks));
        return 2 * allocated(4 * k * most);
    }
    let buffered = length / 32 / 64 * 64;
    let one_block = allocated(radix_waves(cores).min(rows) * buffered * 16);
    if length <= RADIX_ROW {
        return one_block;
    }
    let chunk = radix_rows(cores, rows, length);
    let multi_block = allocated(RADIX_COUNTERS * chunk)
        + allocated(4 * 2_048 * chunk)
        + allocated(chunk * buffered * 16);
    one_block.max(multi_block)
}

/// The rows RAFT's radix selection runs one block each on at most: as many
/// as fill the cores ten times over.
fn radix_waves(cores: &Cores) -> u64 {
    let active = (u64::from(cores.threads) / RADIX_BLOCK)
        .min(u64::from(cores.blocks))
        .max(1);
    10 * u64::from(cores.count) * active
}

/// The rows of `length` values, of `rows`, RAFT's radix selection takes at
/// a time where it runs several blocks a row: fewer the longer they are.
fn radix_rows(cores: &Cores, rows: u64, length: u64) -> u64 {
    (radix_waves(cores) * RADIX_ROW / length).clamp(1, rows.max(1))
}

/// The lengths of rows, multiples of 128 from `fewest` to `most`, at which
/// the selection of `k` values in each of `rows` rows takes the most of
/// any length it takes as many rows at a time on ([`selection`]): past
/// 16,384 values, a radix selection takes fewer rows at a time on longer
/// ones, and keeps buffers and counters for fewer, so it can take less on
/// a longer row. For each count of rows at a time, the longest row it takes
/// that many of; none for a warp sort, which takes as much on a row of any
/// length.
fn radix_lengths(
    cores: &Cores,
    rows: u64,
    k: u64,
    fewest: u64,
    most: u64,
) -> impl Iterator<Item = u64> {
    let (fewer, more) = if k <= WARP_SORT_K || most <= RADIX_ROW {
        (1, 0)
    } else {
        (
            radix_rows(cores, rows, most),
            radix_rows(cores, rows, fewest.max(RADIX_ROW + 1)),
        )
    };
    let longest = radix_waves(cores) * RADIX_ROW;
    (fewer..=more).filter_map(move |at_a_time| {
        let length = (longest / at_a_time).min(most) / SAMPLES_UNIT * SAMPLES_UNIT;
        (length >= fewest).then_some(length)
    })
}

#[cfg(test)]
mod tests {
    use super::{
        Dataset, Search, SearchPlan, candidates, pruning_room, pruning_workspace, selection,
    };
    use crate::{BuildParams, Capability, Cores, Metric};

    const H100: Cores = Cores {
        count: 132,
        threads: 2_048,
        blocks: 32,
        shared_memory: 233_472,
        shared_memory_per_block: 232_448,
        reserved_per_block: 1_024,
        capability: Capability { major: 9, minor: 0 },
    };

    /// The 4070's workspace: a quarter of the 8,585,216,000 bytes CUDA
    /// reports of it.
    const LAPTOP_WORKSPACE: u64 = 2_146_304_000;

    fn dataset(rows: u32, dimension: u32) -> Dataset {
        Dataset {
            rows,
            dimension,
            value_bytes: 4,
        }
    }

    fn plan(cores: &Cores, rows: u32, dimension: u32, m: u32, workspace: u64) -> SearchPlan {
        let params = BuildParams::new(rows, dimension, m, Metric::L2).unwrap();
        SearchPlan::new(cores, &params, dataset(rows, dimension), workspace).unwrap()
    }

    fn search(rows: u32, dimension: u32, m: u32) -> Search {
        let params = BuildParams::new(rows, dimension, m, Metric::L2).unwrap();
        Search::new(&params, dataset(rows, dimension)).unwrap()
    }

    #[test]
    fn halves_the_chunks_as_cuvs_did_on_the_4070() {
        // 50,000 vectors probe all 223 lists for 129 candidates, too many
        // to fuse: a query's buffer holds a distance for every vector, so
        // 4,096 queries would take more than 40% of the free workspace.
        let laptop = Cores::RTX_4070_LAPTOP;
        let plan = plan(&laptop, 50_000, 768, 32, LAPTOP_WORKSPACE);
        assert_eq!((plan.rows, plan.candidates), (4_096, 129));
        let queries: Vec<u32> = plan.chunks.iter().map(|chunk| chunk.queries).collect();
        assert_eq!(queries, [2_048, 50_000 % 4_096]);
        let full = plan.chunks[0];
        assert!(!full.kernel.fused);
        assert_eq!(full.buffer, 2_048 * 50_048 * 4);
        // The 170 MB of tables measured, a block a core.
        assert_eq!(full.kernel.tables, 36 * 24 * 192 * 1_024);
        // A warp sort's blocks over 2,048 rows: one a row.
        assert_eq!(full.selection, 2 * 2_048 * 129 * 4);
        assert_eq!(plan.added_workspace, 0);
    }

    #[test]
    fn adds_room_for_tables_past_the_workspace() {
        // On an H100 at d 3,000 every core runs 16 blocks, each with a
        // table of 750 x 256 values: 1.6 GB beside the chunks' buffers,
        // more than a 2 GiB workspace holds.
        let plan = plan(&H100, 50_000, 3_000, 32, SearchPlan::MOST_WORKSPACE);
        let full = plan.chunks[0];
        assert_eq!(full.kernel.tables, 132 * 16 * 750 * 1_024);
        // In the larger workspace cuVS searches chunks of 4,096 queries,
        // where in 2 GiB it would halve them. Such a chunk peaks while
        // their candidates are selected: a distance for each of 50,048
        // vectors a query, the tables, the selection's buffers, and each
        // query's vectors seen, its lists' positions twice and its 129
        // selected ids and distances. Besides it, the rows' arrays, 129
        // candidates' ids and distances twice over and the vectors, and the
        // outer batch's: each query, padded to 3,008, rotated, and its 223
        // lists.
        assert_eq!(full.queries, 4_096);
        let queries = 4_096 * 4 * (1 + 2 * 223 + 2 * 129);
        let chunk = 4_096 * 50_048 * 4 + full.kernel.tables + full.selection + queries;
        let rows = 4_096 * (24 * 129 + 3_000 * 4);
        let outer = 4_096 * 4 * (3_008 + 3_000 + 223);
        let peak = rows + outer + chunk;
        assert_eq!(peak, 2_621_834_240);
        let search = search(50_000, 3_000, 32);
        let limit = SearchPlan::MOST_WORKSPACE + plan.added_workspace;
        assert_eq!(search.most(&H100, limit), Some(peak));
        // 474,350,592 bytes past 2 GiB, in whole MiB.
        assert_eq!(plan.added_workspace, 453 << 20);
        // A step less would not do: the search peaks alike in it.
        let less = limit - super::ROOM_STEP;
        assert_eq!(search.most(&H100, less), Some(peak));
    }

    #[test]
    fn adds_room_for_lists_that_hold_fewer_than_expected() {
        // 60,000,000 vectors probe 5 of 7,745 lists for 1,025 candidates,
        // expected to hold 77,568 vectors between them. Room for that, 294
        // MiB on an H100, would not do: lists holding 55,808 make cuVS
        // search chunks of 4,096 queries rather than 2,048, and the search
        // takes 15,204,352 bytes more than the workspace then holds.
        let search = search(60_000_000, 4_096, 256);
        assert_eq!(search.samples, 77_568);
        let expected = SearchPlan::MOST_WORKSPACE + (294 << 20);
        assert_eq!(
            search.peak(&H100, expected, 55_808, 55_808),
            Some(expected + 15_204_352)
        );
        // The room holds the search at 56,320, the most it takes.
        let plan = plan(&H100, 60_000_000, 4_096, 256, SearchPlan::MOST_WORKSPACE);
        assert_eq!(plan.added_workspace, 317 << 20);
        let limit = SearchPlan::MOST_WORKSPACE + plan.added_workspace;
        assert_eq!(search.most(&H100, limit), Some(2_479_357_952));
        assert_eq!(
            search.peak(&H100, limit, 56_320, 56_320),
            Some(2_479_357_952)
        );
    }

    #[test]
    fn takes_the_most_any_size_of_lists_takes() {
        // However many vectors the lists a query probes hold, from an even
        // share of them to all: what the search takes at each, against the
        // most of each size of chunk.
        let laptop = Cores::RTX_4070_LAPTOP;
        for (cores, rows, dimension, m, limit) in [
            (laptop, 1_000_000, 16, 64, SMALL_SHARE),
            (laptop, 1_000_000, 96, 64, LAPTOP_WORKSPACE),
            (H100, 200_000, 768, 64, 256 << 20),
            (H100, 200_000, 3_000, 32, SearchPlan::MOST_WORKSPACE),
        ] {
            let search = search(rows, dimension, m);
            let fewest = (u64::from(rows) * 5)
                .div_ceil(search.lists)
                .next_multiple_of(128);
            let all = u64::from(rows).next_multiple_of(128);
            let each = (fewest..=all)
                .step_by(128)
                .map(|samples| search.peak(&cores, limit, samples, samples).unwrap())
                .max();
            assert_eq!(
                search.most(&cores, limit),
                each,
                "{rows} x {dimension} at m {m} on {} cores",
                cores.count
            );
        }
    }

    /// A workspace in which 1,000,000 vectors of 16 at m 64 have 4,096 rows'
    /// arrays (25,526,272 bytes) and a share of 70,840,000 bytes to plan by.
    const SMALL_SHARE: u64 = 202_626_272;

    #[test]
    fn counts_the_selection_where_longer_lists_take_less() {
        // A radix selection of 257 of 276,480 values in each of 64 rows
        // takes all 64 at a time, as 10 waves of 3 blocks on 36 cores over
        // rows of 16,384 allow; of 276,608, 63, keeping buffers of 8,640
        // values and counters for one row less.
        let laptop = Cores::RTX_4070_LAPTOP;
        let taken = |rows: u64| (rows * 640).next_multiple_of(256) + rows * (8_192 + 8_640 * 16);
        assert_eq!(selection(&laptop, 64, 276_480, 257), taken(64));
        assert_eq!(selection(&laptop, 64, 276_608, 257), taken(63));
        // Where cuVS searches chunks of 64 queries with the lists holding
        // as many as 276,608 vectors, the search takes the most at 276,480:
        // the selection's 147,072 bytes more outweigh the buffer's 32,768
        // less.
        let search = search(1_000_000, 16, 64);
        let share = search.planned(SMALL_SHARE).share;
        assert_eq!(share, 70_840_000);
        assert_eq!(
            search.same_chunks(&laptop, 4_096, share, 276_480, 1_000_064),
            (64, 276_608)
        );
        assert_eq!(
            search.peak(&laptop, SMALL_SHARE, 276_608, 276_608),
            Some(106_473_984)
        );
        assert_eq!(
            search.peak(&laptop, SMALL_SHARE, 276_480, 276_608),
            Some(106_588_160)
        );
    }

    #[test]
    fn adds_no_room_where_the_search_fits() {
        let laptop = Cores::RTX_4070_LAPTOP;
        for (rows, dimension, m, most) in [
            (1_000, 128, 16, 25_499_136),
            (50_000, 768, 16, 546_877_440),
            (1_000_000, 768, 32, 1_076_396_032),
        ] {
            let plan = plan(&laptop, rows, dimension, m, LAPTOP_WORKSPACE);
            assert_eq!(plan.added_workspace, 0, "{rows} x {dimension} at m {m}");
            let search = search(rows, dimension, m);
            assert_eq!(search.most(&laptop, LAPTOP_WORKSPACE), Some(most));
        }
    }

    #[test]
    fn lowers_the_rows_for_a_small_workspace() {
        // 5,000 x 128 at m 32 keeps 129 candidates: 3,608 bytes a row, so
        // 4,096 rows want 74 MB, five times over. Its pruning takes 2.6 MB.
        let laptop = Cores::RTX_4070_LAPTOP;
        let desired = 4_096 * 3_608;
        let lowered = plan(&laptop, 5_000, 128, 32, 3 * desired);
        assert_eq!((lowered.rows, lowered.added_workspace), (4_096 * 3 / 5, 0));
        assert_eq!(lowered.outside_workspace, 0);
        // Under once, cuVS takes the arrays from elsewhere.
        let elsewhere = plan(&laptop, 5_000, 128, 32, desired / 2);
        assert_eq!((elsewhere.rows, elsewhere.added_workspace), (4_096, 0));
        assert_eq!(elsewhere.outside_workspace, desired);
    }

    #[test]
    fn counts_what_the_largest_lists_take_more() {
        // 100,000 vectors of 128 at m 32 probe 5 of 316 lists: 3,200
        // vectors as expected, a buffer of as many distances for each of
        // 4,096 queries. The rows' arrays leave a share of 852,610,252
        // bytes to plan by, which holds 4,096 queries' buffers with the
        // lists holding up to 51,968 vectors; with more, cuVS halves the
        // chunk, and 2,048 queries' buffers of all 100,096 take less.
        let laptop = Cores::RTX_4070_LAPTOP;
        let uneven = plan(&laptop, 100_000, 128, 32, LAPTOP_WORKSPACE);
        assert_eq!(uneven.added_workspace, 0);
        assert_eq!(uneven.chunks[0].buffer, 4 * 4_096 * 3_200);
        assert_eq!(uneven.uneven_lists, 4 * 4_096 * (51_968 - 3_200));
        // At m 16 the kernel selects the candidates: its buffer holds 65
        // of each list's, however many vectors the lists hold.
        let fused = plan(&laptop, 100_000, 128, 16, LAPTOP_WORKSPACE);
        assert_eq!(fused.uneven_lists, 0);
        // Unless the last chunk is of 1 to 3 queries: cuVS has the kernel
        // select only for more than 16 lists probed in all, so 5 to 15
        // take a distance for every vector of their lists, however many.
        let tail = |rows| plan(&laptop, rows, 96, 16, LAPTOP_WORKSPACE);
        assert_eq!(tail(100_003_840 + 3).uneven_lists, 1_033_058_048);
        assert_eq!(tail(100_003_840 + 4).uneven_lists, 0);
        assert_eq!(tail(100_003_840).uneven_lists, 0);
        // Every list probed: all the vectors, however the lists hold them.
        let every = plan(&laptop, 50_000, 128, 32, LAPTOP_WORKSPACE);
        assert_eq!(every.uneven_lists, 0);
    }

    #[test]
    fn adds_room_for_the_pruning() {
        // cuVS prunes 262,144 rows at a time, two batches where it
        // prefetches the next: at m 129, 270,000 vectors take 2 x 541 MB
        // and a count of 4 bytes each, past a GiB; at m 127, 7.3 MB less
        // than a GiB. Both measured so on the RTX 4070.
        let laptop = Cores::RTX_4070_LAPTOP;
        let gib = 1 << 30;
        assert_eq!(pruning_workspace(270_000, 4 * 129), 1_083_210_496);
        assert_eq!(pruning_workspace(270_000, 4 * 127), 1_066_433_280);
        let wide = plan(&laptop, 270_000, 8, 129, gib);
        assert_eq!(wide.added_workspace, 10 << 20);
        assert_eq!(wide.taken, 1_083_210_496);
        assert_eq!(plan(&laptop, 270_000, 8, 127, gib).added_workspace, 0);
        // In one batch the pruned graph is taken once: 33,000 x 16 at
        // m 64, measured to fail in 32 MiB and build in 64.
        assert_eq!(pruning_workspace(33_000, 4 * 64), 132_096 + 33_792_000);
        assert_eq!(
            plan(&laptop, 33_000, 16, 64, 32 << 20).added_workspace,
            1 << 20
        );
        // A binary build adds the same room, its degree lowered as cuVS
        // lowers it for fewer vectors.
        assert_eq!(pruning_room(270_000, 4 * 129, gib), 10 << 20);
        assert_eq!(pruning_room(270_000, 4 * 127, gib), 0);
        assert_eq!(pruning_room(3, 64, 0), 1 << 20);
        assert_eq!(pruning_workspace(3, 2), 256 + 256);
        // A binary build's degree saturates at u32::MAX for a large m:
        // 1,000 vectors are pruned to 999 neighbors, 4 MB.
        assert_eq!(pruning_room(1_000, u32::MAX, 8 << 20), 0);
        assert_eq!(pruning_room(1_000, u32::MAX, 0), 4 << 20);
        assert_eq!(pruning_workspace(1_000, u32::MAX), 4_096 + 3_996_160);
    }

    #[test]
    fn keeps_no_more_candidates_than_vectors() {
        // 3 vectors at m 1 ask a degree of 4, which cuVS lowers to 2. The
        // search keeps 3 candidates a row, and the build 3 of them, the
        // vector itself among them, not the 5 the degree asks: 104 bytes a
        // row with the vector's 32, where 5 would make 128. 1.4 MB holds
        // 4,096 rows of 104 bytes three times, of 128 bytes twice.
        let laptop = Cores::RTX_4070_LAPTOP;
        let few = plan(&laptop, 3, 8, 1, 1_400_000);
        assert_eq!(few.candidates, 3);
        assert_eq!((few.rows, few.added_workspace), (4_096 * 3 / 5, 0));
    }

    #[test]
    fn counts_the_radix_selections_buffers() {
        let laptop = Cores::RTX_4070_LAPTOP;
        // Rows of 50,048 values, each block buffering 1,536 of them: one
        // block a row for as many as 10 waves of 3 blocks on 36 cores fill,
        // 1,080; several blocks a row for 353 rows at a time, with their
        // counters and counts.
        let buffers = |rows: u64| rows * 1_536 * 16;
        let counts = |rows: u64| (rows * 640).next_multiple_of(256) + rows * 8_192;
        assert_eq!(selection(&laptop, 2_048, 50_048, 257), buffers(1_080));
        assert_eq!(
            selection(&laptop, 353, 50_048, 257),
            buffers(353) + counts(353)
        );
        assert_eq!(
            selection(&laptop, 100, 50_048, 257),
            buffers(100) + counts(100)
        );
        // A row too short to buffer.
        assert_eq!(selection(&laptop, 2_048, 2_000, 257), 0);
        // A warp sort of 129: one block a row for 2,048 rows, else as many
        // as the GPU runs at once, 24 on each of 36 cores.
        let sorted = |rows: u64| 2 * (rows * 129 * 4).next_multiple_of(256);
        assert_eq!(selection(&laptop, 2_048, 50_048, 129), sorted(2_048));
        assert_eq!(selection(&laptop, 100, 50_048, 129), sorted(864));
    }

    #[test]
    fn plans_for_larger_lists_where_a_few_are_probed() {
        // 1,000,000 vectors probe 5 of 1,000 lists for 257 candidates, too
        // many to fuse. The plan counts the lists as expected, holding
        // 10,000 vectors between them: chunks of 4,096 queries.
        let laptop = Cores::RTX_4070_LAPTOP;
        let search = search(1_000_000, 96, 64);
        assert_eq!(search.samples, 10_112);
        let chunks = search.chunks(&laptop, LAPTOP_WORKSPACE).unwrap();
        assert_eq!(chunks[0].queries, 4_096);
        assert_eq!(chunks[0].buffer, 4_096 * 10_112 * 4);
        let expected = search.peak(&laptop, LAPTOP_WORKSPACE, 10_112, 10_112);
        assert_eq!(expected, Some(208_896_000));
        // The room counts them holding up to all the vectors. The search
        // takes the most where they hold 206,848: cuVS then searches
        // chunks of 1,024 queries, each buffer 847,249,408 bytes.
        assert_eq!(search.most(&laptop, LAPTOP_WORKSPACE), Some(985_501_696));
        let largest = search.peak(&laptop, LAPTOP_WORKSPACE, 206_848, 206_848);
        assert_eq!(largest, Some(985_501_696));
    }

    #[test]
    fn counts_the_candidates_as_cuvs_does() {
        // At the build's rate of 1, one more than the degree: m 32 is the
        // first past the fused kernel's 128.
        assert_eq!(candidates(124, 1_000_000, 1.0), 125);
        assert_eq!(candidates(128, 1_000_000, 1.0), 129);
        // At Faiss's own default of 2, twice the degree: m 17 is the first
        // past it.
        assert_eq!(candidates(64, 1_000_000, 2.0), Cores::FUSED_TOP_K);
        assert_eq!(candidates(68, 1_000_000, 2.0), 136);
        // Never more than the vectors.
        assert_eq!(candidates(128, 100, 2.0), 100);
    }

    #[test]
    fn plans_no_search_without_rows() {
        let params = BuildParams::new(10, 8, 4, Metric::L2).unwrap();
        let none = SearchPlan::new(&Cores::RTX_4070_LAPTOP, &params, dataset(0, 8), 1 << 30);
        assert_eq!(none, None);
    }
}
