//! What a GPU's cores decide of a build: the kernel cuVS's IVF-PQ search,
//! which seeds the graph, runs for each batch of queries, and with it
//! whether the search keeps its lookup tables in shared memory or takes
//! device memory for them.
//!
//! cuVS 26.08 chooses the kernel as each batch's search starts
//! (`compute_similarity_select`). The kernel has three variants: the
//! fastest keeps the lookup table and the query's differences from the
//! list's center in a block's shared memory, the next only the table, the
//! last only the differences, its tables in device memory. cuVS weighs each
//! by the share of a core's threads its blocks fill, as the CUDA runtime's
//! occupancy calculation counts the blocks a core runs at once, and that
//! count rests on the registers the variant's threads take, which the
//! runtime reads from the compiled kernel. [`Cores::search_kernel`] repeats
//! the choice, with those registers tabled here for each architecture cuVS
//! compiles the kernel for, as nvJitLink links it from cuVS 26.08's
//! fragments; on any other architecture it counts the most device memory
//! the choice could take.

use crate::{BuildParams, Metric};

/// A GPU's compute capability: the version of its architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Capability {
    /// The major version: 7 for Volta and Turing, 8 for Ampere and Ada, 9
    /// for Hopper, 10 and 12 for Blackwell.
    pub major: u32,
    /// The minor version.
    pub minor: u32,
}

/// A GPU's cores (multiprocessors), as the CUDA runtime describes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cores {
    /// How many there are.
    pub count: u32,
    /// The threads one runs at once.
    pub threads: u32,
    /// The most blocks one runs at once.
    pub blocks: u32,
    /// The shared memory of one, in bytes.
    pub shared_memory: u32,
    /// The shared memory a block may take, opting in past the default, in
    /// bytes.
    pub shared_memory_per_block: u32,
    /// The shared memory the driver takes for each block, in bytes.
    pub reserved_per_block: u32,
    /// Their architecture.
    pub capability: Capability,
}

/// The kernel cuVS's IVF-PQ search runs for a batch of queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kernel {
    /// Whether it selects each query's candidates as it computes their
    /// distances, at most [`Cores::FUSED_TOP_K`] of them over more than 16
    /// pairs of a query and a list, rather than writing every distance out
    /// to device memory for a later selection.
    pub fused: bool,
    /// The device memory its lookup tables take, in bytes: none where its
    /// blocks keep their tables in shared memory, else one for each block
    /// the GPU runs at once, up to one for each query and list probed.
    pub tables: u64,
}

impl Cores {
    /// The RTX 4070 Laptop GPU's.
    pub const RTX_4070_LAPTOP: Self = Self {
        count: 36,
        threads: 1_536,
        blocks: 24,
        shared_memory: 102_400,
        shared_memory_per_block: 101_376,
        reserved_per_block: 1_024,
        capability: Capability { major: 8, minor: 9 },
    };

    /// The most candidates the search keeps in the fused kernel, which
    /// selects them as it computes their distances (cuVS's `kMaxCapacity`).
    pub const FUSED_TOP_K: u32 = 128;

    /// The kernel cuVS's search runs for a batch of `queries` queries over
    /// vectors of `dimension`, each keeping `k` candidates from the lists
    /// `params` has it probe; `None` where no variant fits a block's shared
    /// memory with the registers and threads it needs, and cuVS fails the
    /// build ("Couldn't determine a working kernel launch configuration").
    ///
    /// cuVS tries the variants fastest first. For each it takes blocks of
    /// as many threads as the kernel's registers allow, then smaller ones
    /// where they fill more of a core: where the table is in shared memory
    /// and a list is expected among a batch's probes at least as often as
    /// a core would run its blocks, smaller blocks share its codes in
    /// cache, and are taken while they fill three quarters of a core or as
    /// much as the larger did; where it is not, smaller blocks must fill
    /// more of a core, or as much with a seventh of the batch's blocks
    /// still to spare for every core; where the tables are in device
    /// memory, each block more takes one more, and smaller blocks must fill
    /// all of a core or a third more of it. cuVS keeps the first variant
    /// that fills three quarters of a core, else goes on while a later one
    /// fills a third more with no more of the core's shared memory.
    #[must_use]
    pub fn search_kernel(
        &self,
        params: &BuildParams,
        dimension: u32,
        queries: u32,
        k: u32,
    ) -> Option<Kernel> {
        let batch = Batch::new(params, dimension, queries, k);
        let known = Architecture::of(self.capability).and_then(|architecture| {
            let registers = architecture.registers(params.metric, batch.capacity)?;
            Some((architecture, registers))
        });
        match known {
            Some((architecture, registers)) => self.choose(&architecture, registers, &batch),
            None => self.most_tables(&batch),
        }
    }

    /// `compute_similarity_select` on a known architecture.
    fn choose(
        &self,
        architecture: &Architecture,
        registers: [u32; 3],
        batch: &Batch,
    ) -> Option<Kernel> {
        let most = u64::from(self.shared_memory_per_block);
        let smallest = self.smallest_block(batch);
        let mut chosen: Option<(Occupancy, Kernel)> = None;
        for (variant, registers) in Variant::ALL.into_iter().zip(registers) {
            let size = |threads| batch.shared_memory(variant, threads);
            if size(WARP) > most {
                continue;
            }
            let carveout = self.carveout(size(WARP));
            let threads = largest_block(registers) / THREAD_STEP * THREAD_STEP;
            // The kernel cannot be given the shared memory: the CUDA
            // runtime refuses the attribute.
            if size(threads) + architecture.static_shared > most {
                continue;
            }
            let mut current =
                self.occupancy(architecture, registers, threads, size(threads), carveout);
            if current.blocks == 0 {
                continue;
            }
            // Smaller blocks, from the largest power of two below the
            // threads down to the smallest block.
            let mut smaller = smallest;
            while smaller * 2 < threads {
                smaller *= 2;
            }
            if smaller < threads {
                while smaller >= smallest {
                    let candidate =
                        self.occupancy(architecture, registers, smaller, size(smaller), carveout);
                    if self.prefers(variant, batch, &candidate, &current) {
                        current = candidate;
                    }
                    smaller /= 2;
                }
            }
            let better = chosen.as_ref().is_none_or(|(best, _)| {
                best.threads < current.threads * TARGET_OCCUPANCY && best.shared >= current.shared
            });
            if !better {
                // The variants left are slower still.
                break;
            }
            let tables = match variant {
                Variant::DeviceTable => {
                    batch
                        .blocks
                        .min(u64::from(current.blocks) * u64::from(self.count))
                        * batch.table
                }
                Variant::Fast | Variant::NoDifferences => 0,
            };
            chosen = Some((
                current,
                Kernel {
                    fused: batch.fused,
                    tables,
                },
            ));
            if current.threads >= TARGET_OCCUPANCY {
                break;
            }
        }
        chosen.map(|(_, kernel)| kernel)
    }

    /// Whether cuVS takes smaller blocks, of `candidate`, over those of
    /// `current`.
    #[expect(
        clippy::float_cmp,
        reason = "cuVS compares the shares exactly; each is whole threads over the core's"
    )]
    fn prefers(
        &self,
        variant: Variant,
        batch: &Batch,
        candidate: &Occupancy,
        current: &Occupancy,
    ) -> bool {
        match variant {
            Variant::DeviceTable => {
                candidate.threads >= 1.0_f64.min(current.threads / TARGET_OCCUPANCY)
            }
            Variant::Fast | Variant::NoDifferences
                if batch.coresidency >= u64::from(candidate.blocks) =>
            {
                candidate.threads >= TARGET_OCCUPANCY.min(current.threads)
            }
            Variant::Fast | Variant::NoDifferences => {
                candidate.threads > current.threads
                    || (candidate.threads == current.threads
                        && 7 * u64::from(candidate.blocks) * u64::from(self.count) <= batch.blocks)
            }
        }
    }

    /// The smallest block cuVS tries (`n_threads_min`): a power of two of
    /// threads, enough that the most blocks a core runs fill it, then that
    /// the batch's blocks fill every core and its queries one, while below
    /// 1,024.
    fn smallest_block(&self, batch: &Batch) -> u32 {
        let mut threads = WARP;
        // Stops at the core's threads too, which only a core running no
        // blocks would reach.
        while u64::from(self.blocks) * u64::from(threads) < u64::from(self.threads)
            && threads < self.threads
        {
            threads *= 2;
        }
        let all = u64::from(self.count) * u64::from(self.threads);
        while batch.blocks * u64::from(threads) < all && threads < BLOCK_THREADS {
            threads *= 2;
        }
        while u64::from(batch.queries) * u64::from(threads) < u64::from(self.threads)
            && threads < BLOCK_THREADS
        {
            threads *= 2;
        }
        threads
    }

    /// The share of a core's memory cuVS asks to be shared memory, in
    /// percent, for blocks of `block` bytes (`estimate_carveout`, with the
    /// share preferred at all of it as the build's search parameters set
    /// it): about as many as fit beside the driver's reserve for each,
    /// rounded down.
    fn carveout(&self, block: u64) -> u64 {
        let block = block.next_multiple_of(SHARED_UNIT);
        let reserved = u64::from(self.reserved_per_block);
        let core = u64::from(self.shared_memory);
        (100 * core * block)
            .saturating_sub(block.saturating_sub(1) * reserved)
            .checked_div(core * (block + reserved))
            .unwrap_or(0)
    }

    /// The blocks of `threads` threads taking `dynamic` bytes of shared
    /// memory each that a core runs at once, of a kernel of `registers`
    /// registers a thread, with `carveout` percent of the core's memory
    /// preferred as shared memory: as `cuda_occupancy.h` counts them, which
    /// the CUDA runtime's `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
    /// matches. Two of its limits never bind here and are left out: the
    /// shared memory one block may take, which the kernel's largest block
    /// was checked against already, and the barriers, of which the kernel
    /// uses one at most, fewer than a core has for the most blocks it runs.
    fn occupancy(
        &self,
        architecture: &Architecture,
        registers: u32,
        threads: u32,
        dynamic: u64,
        carveout: u64,
    ) -> Occupancy {
        let warps = threads.div_ceil(WARP);
        let by_warps = self.threads / WARP / warps;
        // Registers go to a warp in units of 256, from four sub-partitions
        // of a quarter of the core's each; the hardware checks a block
        // against all of them as if its warps were whole fours.
        let per_warp = (registers * WARP).next_multiple_of(REGISTER_UNIT);
        let by_registers = if registers <= MOST_REGISTERS
            && per_warp * warps.next_multiple_of(SUB_PARTITIONS) <= REGISTERS
        {
            REGISTERS / SUB_PARTITIONS / per_warp * SUB_PARTITIONS / warps
        } else {
            0
        };
        // A block takes its shared memory in whole units, beside the
        // driver's reserve; a core's shared memory is the preferred share
        // of its memory, rounded up to a size the core can split it into,
        // or as much as one block needs.
        let allocated = (architecture.static_shared + u64::from(self.reserved_per_block) + dynamic)
            .next_multiple_of(architecture.granularity);
        let preferred = architecture.carveout(carveout * u64::from(self.shared_memory) / 100);
        let core = if preferred >= allocated {
            preferred
        } else {
            architecture.carveout(allocated)
        };
        let by_shared = core
            .checked_div(allocated)
            .map_or(u32::MAX, |blocks| u32::try_from(blocks).unwrap_or(u32::MAX));
        let blocks = by_warps.min(by_registers).min(by_shared).min(self.blocks);
        Occupancy {
            blocks,
            threads: f64::from(blocks * threads) / f64::from(self.threads),
            shared: exact(dynamic.next_multiple_of(SHARED_UNIT) * u64::from(blocks))
                / f64::from(self.shared_memory),
        }
    }

    /// Where the kernel's registers are not known: the most device memory
    /// cuVS's choice could take, its tables in device memory for as many
    /// blocks as a core could run of the smallest it may choose, their
    /// registers and static shared memory not counted.
    fn most_tables(&self, batch: &Batch) -> Option<Kernel> {
        // The variant with its tables in device memory takes the least
        // shared memory of the three: where it does not fit, none does.
        if batch.shared_memory(Variant::DeviceTable, WARP) > u64::from(self.shared_memory_per_block)
        {
            return None;
        }
        // cuVS's blocks are at least its smallest, or the largest its
        // registers allow rounded down to 256 threads, whichever is less.
        let threads = self.smallest_block(batch).min(THREAD_STEP);
        let block = (u64::from(self.reserved_per_block)
            + batch.shared_memory(Variant::DeviceTable, threads))
        .next_multiple_of(SHARED_UNIT);
        let blocks = u64::from(self.blocks.min(self.threads / threads))
            .min(u64::from(self.shared_memory) / block)
            .max(1);
        Some(Kernel {
            fused: batch.fused,
            tables: batch.blocks.min(blocks * u64::from(self.count)) * batch.table,
        })
    }
}

/// Threads of a warp.
const WARP: u32 = 32;

/// The most threads of a block, on every GPU since compute capability 2.0.
const BLOCK_THREADS: u32 = 1_024;

/// The threads cuVS sizes a block by: the PQ codebook's 256 entries,
/// rounded up to whole warps (`n_threads_gty`).
const THREAD_STEP: u32 = 256;

/// The 32-bit registers of a core, which are also the most a block may
/// take: 64 Ki on every architecture from 7.0 to 12.x.
const REGISTERS: u32 = 65_536;

/// The registers a thread may take.
const MOST_REGISTERS: u32 = 255;

/// The unit registers go to a warp in.
const REGISTER_UNIT: u32 = 256;

/// The sub-partitions of a core, each with a quarter of its registers.
const SUB_PARTITIONS: u32 = 4;

/// The share of a core's threads cuVS takes as enough
/// (`kTargetOccupancy`).
const TARGET_OCCUPANCY: f64 = 0.75;

/// The unit cuVS rounds a block's shared memory up to as it weighs it, in
/// bytes.
const SHARED_UNIT: u64 = 128;

/// The pairs of a query and a list a batch must have more of for cuVS to
/// fuse the selection into the kernel: fewer are too little work.
const FUSED_MIN_BLOCKS: u64 = 16;

/// The fused kernel's capacities, the smallest power of two at least k,
/// that the register tables cover, after 0 for the kernel that is not
/// fused. The fused kernel never takes a smaller one: k is at least 5 (a
/// degree of at least 4, plus one) or else all of fewer than 5 vectors,
/// whose lists, one or two, pair with too few queries to fuse.
const CAPACITIES: [u32; 6] = [0, 8, 16, 32, 64, 128];

/// `bytes` as cuVS weighs it, a double.
#[expect(
    clippy::cast_precision_loss,
    reason = "shared memory of a core's blocks, far below 2^53, where f64 is exact"
)]
fn exact(bytes: u64) -> f64 {
    bytes as f64
}

/// The most threads a block of a kernel of `registers` registers a thread
/// may have (the kernel's `maxThreadsPerBlock`): as many warps as a block's
/// registers hold, at most 1,024 threads.
fn largest_block(registers: u32) -> u32 {
    let per_warp = (registers * WARP).next_multiple_of(REGISTER_UNIT);
    (REGISTERS / per_warp * WARP).min(BLOCK_THREADS)
}

/// The variants of cuVS's search kernel, in the order it tries them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Variant {
    /// The lookup table and the query's differences from the list's center
    /// in shared memory.
    Fast,
    /// The lookup table alone in shared memory.
    NoDifferences,
    /// The differences alone in shared memory, the lookup table in device
    /// memory.
    DeviceTable,
}

impl Variant {
    const ALL: [Self; 3] = [Self::Fast, Self::NoDifferences, Self::DeviceTable];
}

/// What a batch of queries asks of the search kernel's blocks.
#[derive(Debug, Clone, Copy)]
struct Batch {
    /// Queries.
    queries: u32,
    /// Blocks: one for each query and list it probes.
    blocks: u64,
    /// Whether the kernel selects the candidates (`manage_local_topk`).
    fused: bool,
    /// The candidates each query keeps.
    k: u32,
    /// The capacity of the fused kernel's queues, 0 where it is not fused.
    capacity: u32,
    /// How often a list is expected to be probed in the batch
    /// (`expected_probe_coresidency`).
    coresidency: u64,
    /// A lookup table's bytes: an fp32 value for each of a subspace's
    /// codebook entries, for each subspace.
    table: u64,
    /// The bytes of a query's differences from a list's center: an fp32
    /// value for each rotated dimension, two for inner product.
    differences: u64,
    /// The threads of the subwarps that merge the fused kernel's candidates.
    subwarp: u32,
}

impl Batch {
    fn new(params: &BuildParams, dimension: u32, queries: u32, k: u32) -> Self {
        let lists = params.n_lists.max(1);
        let probes = params.n_probes.min(lists);
        let blocks = u64::from(queries) * u64::from(probes);
        let fused = k <= Cores::FUSED_TOP_K && blocks > FUSED_MIN_BLOCKS;
        let subspaces = subspaces(params.pq_dim, dimension);
        // cuVS rounds a subspace's length up, so the rotated vectors can be
        // longer than `dimension`.
        let rotated = u64::from(dimension.div_ceil(subspaces)) * u64::from(subspaces);
        let differences = match params.metric {
            Metric::L2 => 4 * rotated,
            Metric::InnerProduct => 8 * rotated,
        };
        Self {
            queries,
            blocks,
            fused,
            k,
            // cuVS halves the capacity, and the subwarps, from their most
            // while they hold k twice over, which leaves the smallest power
            // of two at least k.
            capacity: if fused { k.next_power_of_two() } else { 0 },
            coresidency: coresidency(lists, probes, queries),
            table: (4 * u64::from(subspaces)) << BuildParams::PQ_BITS,
            differences,
            // A warp is a power of two, so this is the smallest power of
            // two at least k, at most a warp, for any k.
            subwarp: k.min(WARP).next_power_of_two(),
        }
    }

    /// The shared memory a block of `threads` of `variant` takes, in bytes
    /// (`total_shared_mem_t`): the table and the differences where the
    /// variant keeps them; in the fused kernel, a queue of candidates of 8
    /// bytes a thread, which overlaps the differences, and the candidates
    /// as the block merges them, for every two subwarps, which overlap all
    /// else.
    fn shared_memory(&self, variant: Variant, threads: u32) -> u64 {
        let (table, differences) = match variant {
            Variant::Fast => (self.table, self.differences),
            Variant::NoDifferences => (self.table, 0),
            Variant::DeviceTable => (0, self.differences),
        };
        if !self.fused {
            return table + differences;
        }
        let queued = 8 * u64::from(threads);
        let values = u64::from((threads / self.subwarp).div_ceil(2)) * 4 * u64::from(self.k);
        let merged = values.next_multiple_of(256) + values;
        merged.max(table + differences.max(queued))
    }
}

/// How often a list is expected to be probed in a batch of `queries`
/// queries that each probe `probes` of `lists` lists
/// (`expected_probe_coresidency`): where more than once, cuVS sorts the
/// batch's probes by list, and runs a list's blocks on one core where it
/// can.
pub(crate) fn coresidency(lists: u32, probes: u32, queries: u32) -> u64 {
    1 + u64::from(queries.saturating_sub(1)) * u64::from(probes) / (2 * u64::from(lists.max(1)))
}

/// The PQ subspaces cuVS takes: `pq_dim`, or where that is 0, as the
/// service leaves it below 4 dimensions, its own choice for `dimension`
/// (`calculate_pq_dim`): half the dimension from 128 up, rounded down to a
/// multiple of 32, or where that is none, to a power of two.
pub(crate) fn subspaces(pq_dim: u32, dimension: u32) -> u32 {
    if pq_dim > 0 {
        return pq_dim;
    }
    let halved = if dimension >= 128 {
        dimension / 2
    } else {
        dimension
    };
    match halved / 32 * 32 {
        0 => halved.checked_ilog2().map_or(1, |log| 1 << log),
        rounded => rounded,
    }
}

/// What cuVS weighs a choice of blocks by (`occupancy_t`).
#[derive(Debug, Clone, Copy)]
struct Occupancy {
    /// Blocks a core runs at once.
    blocks: u32,
    /// The share of the core's threads they run.
    threads: f64,
    /// The share of the core's shared memory they take, as cuVS counts it:
    /// their dynamic shared memory, rounded up to 128 bytes a block.
    shared: f64,
}

/// What sets the blocks of the search kernel a core of one architecture
/// runs at once.
#[derive(Debug, Clone, Copy)]
struct Architecture {
    /// The registers a thread of the kernel takes.
    registers: &'static Registers,
    /// The shared memory the kernel declares, in bytes.
    static_shared: u64,
    /// The unit a block's shared memory is allocated in, in bytes.
    granularity: u64,
    /// The sizes a core's memory can give its shared memory, in KiB.
    carveouts: &'static [u64],
}

impl Architecture {
    /// Its architecture's, where cuVS 26.08 compiles the kernel for it and
    /// CUDA 12.9's `cuda_occupancy.h` knows it.
    fn of(capability: Capability) -> Option<Self> {
        let (registers, static_shared, carveouts): (_, _, &'static [u64]) =
            match (capability.major, capability.minor) {
                (7, 0) => (&SM_70, 0, &VOLTA),
                (7, 2) => (&SM_72, 0, &VOLTA),
                (7, 5) => (&SM_75, 0, &TURING),
                (8, 0) => (&SM_80, 0, &A100),
                (8, 6 | 9) => (&SM_86, 0, &AMPERE),
                (8, 7) => (&SM_86, 0, &A100),
                (9, 0) => (&SM_90, 1_024, &HOPPER),
                (10, 0 | 3) => (&SM_100, 1_024, &HOPPER),
                (10, 1) => (&SM_101, 1_024, &HOPPER),
                (12, 0 | 1) => (&SM_120, 1_024, &AMPERE),
                _ => return None,
            };
        Some(Self {
            registers,
            static_shared,
            granularity: if capability.major == 7 { 256 } else { 128 },
            carveouts,
        })
    }

    /// The registers of the three variants for `metric`, in order, at the
    /// fused kernel's `capacity`, where tabled.
    fn registers(&self, metric: Metric, capacity: u32) -> Option<[u32; 3]> {
        let [l2, inner_product] = self.registers;
        let by_capacity = match metric {
            Metric::L2 => l2,
            Metric::InnerProduct => inner_product,
        };
        let at = CAPACITIES.iter().position(|&c| c == capacity)?;
        by_capacity.get(at).copied()
    }

    /// `bytes` rounded up to a size the core can give its shared memory.
    fn carveout(&self, bytes: u64) -> u64 {
        self.carveouts
            .iter()
            .map(|kib| kib << 10)
            .find(|&size| size >= bytes)
            .unwrap_or(bytes)
    }
}

/// The sizes, in KiB, the cores of compute capability 7.0 and 7.2 can give
/// their shared memory.
const VOLTA: [u64; 6] = [0, 8, 16, 32, 64, 96];
/// 7.5's.
const TURING: [u64; 2] = [32, 64];
/// 8.0's and 8.7's.
const A100: [u64; 8] = [0, 8, 16, 32, 64, 100, 132, 164];
/// 8.6's, 8.9's, 12.0's and 12.1's.
const AMPERE: [u64; 6] = [0, 8, 16, 32, 64, 100];
/// 9.0's and 10.x's.
const HOPPER: [u64; 10] = [0, 8, 16, 32, 64, 100, 132, 164, 196, 228];

/// The registers a thread of the search kernel takes: for L2 and inner
/// product, at each of [`CAPACITIES`], for the fast variant, the one
/// without the differences and the one with its tables in device memory.
type Registers = [[[u32; 3]; 6]; 2];

const SM_70: Registers = [
    [
        [40, 40, 40],
        [48, 48, 56],
        [52, 48, 56],
        [48, 48, 47],
        [40, 40, 40],
        [48, 48, 48],
    ],
    [
        [40, 40, 40],
        [48, 48, 56],
        [48, 48, 56],
        [48, 46, 48],
        [40, 40, 40],
        [47, 48, 48],
    ],
];
const SM_72: Registers = [
    [
        [40, 40, 40],
        [48, 48, 56],
        [51, 48, 56],
        [48, 48, 47],
        [40, 40, 40],
        [48, 48, 48],
    ],
    [
        [40, 40, 40],
        [48, 48, 56],
        [48, 48, 56],
        [48, 47, 48],
        [40, 40, 40],
        [47, 48, 48],
    ],
];
const SM_75: Registers = [
    [
        [47, 49, 56],
        [55, 57, 64],
        [55, 57, 64],
        [47, 47, 54],
        [48, 51, 58],
        [55, 57, 62],
    ],
    [
        [54, 47, 62],
        [64, 56, 62],
        [64, 56, 62],
        [52, 47, 60],
        [54, 48, 62],
        [54, 57, 61],
    ],
];
const SM_80: Registers = [
    [
        [32, 32, 32],
        [40, 48, 48],
        [40, 48, 48],
        [43, 35, 47],
        [40, 39, 40],
        [47, 47, 40],
    ],
    [
        [32, 32, 32],
        [40, 48, 48],
        [40, 48, 48],
        [40, 45, 48],
        [38, 40, 40],
        [46, 43, 42],
    ],
];
/// 8.6's, 8.7's and 8.9's.
const SM_86: Registers = [
    [
        [39, 40, 40],
        [46, 47, 56],
        [46, 47, 56],
        [46, 48, 48],
        [40, 40, 48],
        [48, 48, 48],
    ],
    [
        [40, 40, 40],
        [40, 40, 56],
        [48, 44, 56],
        [48, 48, 48],
        [40, 40, 48],
        [47, 47, 48],
    ],
];
const SM_90: Registers = [
    [
        [32, 32, 32],
        [40, 40, 32],
        [40, 44, 38],
        [32, 47, 45],
        [55, 56, 59],
        [40, 40, 48],
    ],
    [
        [32, 32, 32],
        [40, 40, 32],
        [40, 47, 38],
        [43, 46, 44],
        [55, 56, 59],
        [40, 40, 48],
    ],
];
/// 10.0's and 10.3's.
const SM_100: Registers = [
    [
        [32, 32, 32],
        [40, 40, 40],
        [32, 40, 40],
        [48, 48, 46],
        [44, 40, 54],
        [52, 52, 66],
    ],
    [
        [32, 32, 32],
        [40, 40, 42],
        [32, 40, 40],
        [48, 46, 48],
        [54, 53, 52],
        [61, 69, 64],
    ],
];
const SM_101: Registers = [
    [
        [40, 40, 40],
        [40, 40, 40],
        [44, 40, 40],
        [48, 48, 46],
        [44, 40, 54],
        [52, 52, 62],
    ],
    [
        [40, 40, 40],
        [40, 40, 42],
        [40, 40, 40],
        [48, 46, 48],
        [54, 53, 52],
        [56, 64, 61],
    ],
];
/// 12.0's and 12.1's.
const SM_120: Registers = [
    [
        [40, 40, 40],
        [40, 40, 40],
        [40, 40, 40],
        [46, 49, 48],
        [44, 44, 54],
        [53, 54, 46],
    ],
    [
        [40, 40, 40],
        [40, 40, 40],
        [40, 44, 40],
        [48, 48, 48],
        [56, 44, 54],
        [56, 53, 56],
    ],
];

#[cfg(test)]
mod tests {
    use super::{Capability, Cores, Kernel};
    use crate::{BuildParams, Metric};
    use Metric::{InnerProduct, L2};

    const T4: Cores = Cores {
        count: 40,
        threads: 1_024,
        blocks: 16,
        shared_memory: 65_536,
        shared_memory_per_block: 65_536,
        reserved_per_block: 0,
        capability: Capability { major: 7, minor: 5 },
    };
    const V100: Cores = Cores {
        count: 80,
        threads: 2_048,
        blocks: 32,
        shared_memory: 98_304,
        shared_memory_per_block: 98_304,
        reserved_per_block: 0,
        capability: Capability { major: 7, minor: 0 },
    };
    const A10G: Cores = Cores {
        count: 80,
        blocks: 16,
        capability: Capability { major: 8, minor: 6 },
        ..Cores::RTX_4070_LAPTOP
    };
    const L40S: Cores = Cores {
        count: 142,
        ..Cores::RTX_4070_LAPTOP
    };
    const A100: Cores = Cores {
        count: 108,
        threads: 2_048,
        blocks: 32,
        shared_memory: 167_936,
        shared_memory_per_block: 166_912,
        reserved_per_block: 1_024,
        capability: Capability { major: 8, minor: 0 },
    };
    const H100: Cores = Cores {
        count: 132,
        shared_memory: 233_472,
        shared_memory_per_block: 232_448,
        capability: Capability { major: 9, minor: 0 },
        ..A100
    };
    const B200: Cores = Cores {
        count: 148,
        capability: Capability {
            major: 10,
            minor: 0,
        },
        ..H100
    };
    const RTX_5090: Cores = Cores {
        count: 170,
        capability: Capability {
            major: 12,
            minor: 0,
        },
        ..Cores::RTX_4070_LAPTOP
    };

    /// The search of a 50,000-vector build, which probes all 223 lists,
    /// for a batch of 4,096 queries: as large as its batches get.
    fn kernel(cores: Cores, dimension: u32, m: u32, metric: Metric) -> Option<Kernel> {
        let params = BuildParams::new(50_000, dimension, m, metric).unwrap();
        cores.search_kernel(&params, dimension, 4_096, params.graph_degree + 1)
    }

    /// The blocks whose tables are in device memory, over the whole GPU.
    fn blocks(cores: Cores, dimension: u32, m: u32, metric: Metric) -> u64 {
        let tables = kernel(cores, dimension, m, metric).unwrap().tables;
        let table = u64::from(dimension) * 256;
        assert_eq!(tables % table, 0);
        tables / table
    }

    #[test]
    fn keeps_the_tables_cuvs_kept_on_the_4070() {
        let laptop = Cores::RTX_4070_LAPTOP;
        // As measured: 170 MB of tables at d 768 and 1,536 in L2, half that
        // in inner product, and a block a core where the kernel is fused;
        // none at d 384 and below at m 32.
        assert_eq!(blocks(laptop, 768, 32, L2), 36 * 24);
        assert_eq!(blocks(laptop, 1_536, 32, L2), 36 * 12);
        assert_eq!(blocks(laptop, 768, 32, InnerProduct), 36 * 12);
        assert_eq!(blocks(laptop, 768, 16, L2), 36);
        assert_eq!(blocks(laptop, 128, 32, L2), 0);
        assert_eq!(blocks(laptop, 384, 32, L2), 0);
        // The table fits at d 384, not with the fused kernel's queue beside
        // it; at d 392, not with the differences.
        assert_eq!(blocks(laptop, 384, 16, L2), 36);
        assert_eq!(blocks(laptop, 392, 32, L2), 36 * 24);
        // The candidates being merged overlap the table.
        assert_eq!(blocks(laptop, 352, 31, L2), 0);
        // The carveout cuVS asks for holds a block of 1,792 bytes 12 times
        // over a core, not the 24 its threads would run.
        assert_eq!(blocks(laptop, 448, 32, L2), 36 * 12);
    }

    #[test]
    fn chooses_as_cuda_counts_blocks_on_other_gpus() {
        // Each as CUDA 12.9's cuda_occupancy.h counts the blocks, for the
        // kernels' registers, through cuVS's choice.
        assert_eq!(blocks(T4, 768, 16, L2), 40 * 16);
        assert_eq!(blocks(T4, 1_536, 32, L2), 40 * 8);
        assert_eq!(blocks(T4, 128, 16, L2), 0);
        // One block fills a T4's core, so it needs no room for the
        // differences.
        assert_eq!(blocks(T4, 256, 32, L2), 0);
        assert_eq!(blocks(T4, 256, 16, L2), 40 * 16);
        assert_eq!(blocks(V100, 4_000, 32, L2), 80 * 3);
        assert_eq!(blocks(A10G, 768, 32, L2), 80 * 12);
        assert_eq!(blocks(L40S, 768, 32, L2), 142 * 24);
        assert_eq!(blocks(A100, 1_536, 16, L2), 108 * 3);
        assert_eq!(blocks(H100, 768, 32, L2), 0);
        assert_eq!(blocks(H100, 1_536, 32, L2), 132 * 16);
        assert_eq!(blocks(H100, 3_072, 32, L2), 132 * 16);
        assert_eq!(blocks(B200, 768, 32, L2), 0);
        // From compute capability 9.0 the kernel declares 1 KiB of shared
        // memory of its own: where the table and the fused kernel's queue
        // fill a block without it, the table goes to device memory.
        assert_eq!(blocks(H100, 1_024, 1, L2), 132 * 32);
        assert_eq!(blocks(H100, 1_024, 2, L2), 132 * 3);
        assert_eq!(blocks(RTX_5090, 384, 2, L2), 170 * 12);
        assert_eq!(blocks(RTX_5090, 128, 2, L2), 0);
        assert_eq!(blocks(Cores::RTX_4070_LAPTOP, 384, 2, L2), 36);
    }

    #[test]
    fn finds_no_kernel_where_a_block_cannot_hold_the_differences() {
        // 8 bytes a rotated dimension in inner product: past 12,672
        // dimensions on 99 KiB a block, past 8,192 on 64 KiB.
        let laptop = Cores::RTX_4070_LAPTOP;
        assert_eq!(kernel(laptop, 12_676, 32, InnerProduct), None);
        assert!(kernel(laptop, 12_672, 32, InnerProduct).is_some());
        assert_eq!(kernel(T4, 8_196, 32, InnerProduct), None);
        assert!(kernel(T4, 8_192, 32, InnerProduct).is_some());
        // A dimension of no multiple of 4 rotates to a quarter more.
        assert_eq!(kernel(laptop, 10_141, 32, InnerProduct), None);
        assert!(kernel(laptop, 10_140, 32, InnerProduct).is_some());
        // In L2, 4 bytes a dimension: the most dimensions fit, a block a
        // core.
        assert_eq!(blocks(laptop, 16_000, 32, L2), 36);
        // A T4's 64 KiB hold 16,384 rotated dimensions in L2: those of
        // every multiple of 4, and of no other dimension past 13,108.
        assert_eq!(kernel(T4, 13_109, 32, L2), None);
        assert!(kernel(T4, 13_108, 32, L2).is_some());
        assert!(kernel(T4, 16_000, 32, L2).is_some());
    }

    #[test]
    fn takes_a_table_for_each_query_and_list_at_most() {
        // 1,000,000 vectors probe 5 of 1,000 lists: 2 or 3 queries make 10
        // or 15 blocks, too few to fuse.
        let params = BuildParams::new(1_000_000, 768, 16, L2).unwrap();
        let kernel = |queries| {
            Cores::RTX_4070_LAPTOP
                .search_kernel(&params, 768, queries, 65)
                .unwrap()
        };
        let table = 192 * 1_024;
        for (queries, fused) in [(2, false), (3, false), (4, true)] {
            assert_eq!(
                kernel(queries),
                Kernel {
                    fused,
                    tables: 5 * u64::from(queries) * table,
                }
            );
        }
        assert_eq!(kernel(4_096).tables, 36 * table);
    }

    #[test]
    fn counts_no_fewer_tables_where_the_architecture_is_not_known() {
        let mut compared = 0;
        for known in [T4, V100, A10G, Cores::RTX_4070_LAPTOP, A100, H100, RTX_5090] {
            let unknown = Cores {
                capability: Capability {
                    major: 11,
                    minor: 0,
                },
                ..known
            };
            for metric in [L2, InnerProduct] {
                for m in [1, 2, 8, 16, 31, 32, 64] {
                    for dimension in (1..2_000).step_by(7).chain((2_000..16_000).step_by(997)) {
                        let params = BuildParams::new(50_000, dimension, m, metric).unwrap();
                        for queries in [2, 50, 4_096] {
                            let k = params.graph_degree + 1;
                            let most = unknown.search_kernel(&params, dimension, queries, k);
                            match (known.search_kernel(&params, dimension, queries, k), most) {
                                (Some(kernel), Some(most)) => {
                                    assert_eq!(kernel.fused, most.fused);
                                    assert!(
                                        kernel.tables <= most.tables,
                                        "{known:?} d {dimension} m {m} q {queries}"
                                    );
                                }
                                (Some(_), None) => {
                                    panic!("{known:?} d {dimension} m {m} q {queries}");
                                }
                                (None, _) => {}
                            }
                            compared += 1;
                        }
                    }
                }
            }
        }
        assert!(compared > 50_000, "{compared}");
    }

    #[test]
    fn counts_no_table_where_cuvs_chooses_the_subspaces() {
        // Below 4 dimensions cuVS takes 1 or 2 subspaces, whose tables
        // shared memory holds.
        for dimension in 1..4 {
            for m in [1, 16, 32] {
                let params = BuildParams::new(50_000, dimension, m, L2).unwrap();
                assert_eq!(params.pq_dim, 0);
                assert_eq!(kernel(T4, dimension, m, L2).unwrap().tables, 0);
            }
        }
        assert_eq!(super::subspaces(0, 1), 1);
        assert_eq!(super::subspaces(0, 3), 2);
        assert_eq!(super::subspaces(0, 100), 96);
        assert_eq!(super::subspaces(0, 200), 96);
        assert_eq!(super::subspaces(25, 100), 25);
    }
}
