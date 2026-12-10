//! The CAGRA build parameters the upstream service derives from a request;
//! `docs/params.md` in the repository lists each rule and its source line,
//! and `tests/data/params.txt` holds the service's own results.

use crate::Error;

/// The field's space type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// `l2`: cuVS's `L2Expanded`.
    L2,
    /// `innerproduct`: cuVS's `InnerProduct`.
    InnerProduct,
}

/// What one build asks of cuVS: the graph's degree and the IVF-PQ graph
/// build's size, computed from the request, and the settings the service
/// fixes for every build (the associated constants).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildParams {
    /// The space type.
    pub metric: Metric,
    /// IVF-PQ lists: the truncated square root of the vector count.
    pub n_lists: u32,
    /// IVF-PQ lists each vector probes while seeding the graph: every list
    /// up to [`Self::EXHAUSTIVE_PROBE_MAX_DOCS`] vectors, [`Self::N_PROBES`]
    /// of them past that.
    pub n_probes: u32,
    /// The request's m, lowered when the vector count cannot supply its
    /// degree.
    pub effective_m: u32,
    /// The graph degree and the intermediate graph degree, equal: m x 4.
    pub graph_degree: u32,
    /// PQ subspaces: the dimension / 4, truncated; 0 leaves the choice to
    /// cuVS.
    pub pq_dim: u32,
}

impl BuildParams {
    /// The service's degree per m (`GRAPH_DEGREE_PER_M`).
    pub const GRAPH_DEGREE_PER_M: u32 = 4;
    /// IVF-PQ lists probed per vector while seeding the graph of more than
    /// [`Self::EXHAUSTIVE_PROBE_MAX_DOCS`] vectors.
    pub const N_PROBES: u32 = 5;
    /// The most vectors whose graph is seeded by probing every list
    /// (the service's `EXHAUSTIVE_PROBE_MAX_DOCS`). A few lists can hold
    /// fewer candidates than the degree where the vectors fall into them
    /// unevenly, and cuVS then refuses the graph for "too many invalid or
    /// duplicated neighbor nodes"; probing them all, every vector sees all
    /// the others. The search's time grows much faster than the count, the
    /// lists growing with it, so past this the service keeps to
    /// [`Self::N_PROBES`].
    pub const EXHAUSTIVE_PROBE_MAX_DOCS: u32 = 50_000;
    /// k-means iterations of the IVF-PQ build.
    pub const KMEANS_N_ITERS: u32 = 20;
    /// Share of the vectors the k-means trains on.
    pub const KMEANS_TRAINSET_FRACTION: f64 = 0.1;
    /// Bits per PQ code.
    pub const PQ_BITS: u32 = 8;
    /// The IVF-PQ build rotates the vectors randomly.
    pub const FORCE_RANDOM_ROTATION: bool = true;
    /// The IVF-PQ lists are allocated without headroom.
    pub const CONSERVATIVE_MEMORY_ALLOCATION: bool = true;
    /// No refinement of the IVF-PQ neighbors.
    pub const REFINEMENT_RATE: f32 = 1.0;

    /// The parameters for `doc_count` vectors of `dimension` and a request
    /// for `m`, as `FaissIndexBuildService.build_index` computes them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Request`] for a count, dimension or m of 0.
    pub fn new(doc_count: u32, dimension: u32, m: u32, metric: Metric) -> Result<Self, Error> {
        if doc_count == 0 || dimension == 0 || m == 0 {
            return Err(Error::Request {
                doc_count,
                dimension,
                m,
            });
        }
        // calculate_ivf_pq_n_lists: int(math.sqrt(doc_count)), a correctly
        // rounded double square root, truncated; exact for every u32.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the square root of a u32 is a non-negative value below 65536"
        )]
        let n_lists = f64::from(doc_count).sqrt() as u32;
        // calculate_ivf_pq_n_probes.
        let n_probes = if doc_count <= Self::EXHAUSTIVE_PROBE_MAX_DOCS {
            n_lists.max(1)
        } else {
            Self::N_PROBES
        };
        let effective_m = effective_m(m, doc_count, n_lists, n_probes);
        Ok(Self {
            metric,
            n_lists,
            n_probes,
            effective_m,
            graph_degree: effective_m * Self::GRAPH_DEGREE_PER_M,
            // int(dimension / PQ_DIM_COMPRESSION_FACTOR)
            pq_dim: dimension / 4,
        })
    }

    /// Whether the search that seeds the graph probes every list, as it does
    /// up to [`Self::EXHAUSTIVE_PROBE_MAX_DOCS`] vectors.
    #[must_use]
    pub const fn probes_every_list(&self) -> bool {
        self.n_probes >= self.n_lists
    }
}

/// What a binary build asks of cuVS: an NN-descent graph in Hamming
/// distance (`GpuIndexBinaryCagra`), of the requested m x 4 neighbors,
/// which the service, unlike for float vectors, does not lower. cuVS lowers
/// it itself where the vectors are too few, so the graph a build returns
/// can be narrower.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryParams {
    /// The graph degree and the intermediate graph degree, equal: m x 4,
    /// saturating at `u32::MAX`, which cuVS lowers to the vector count less
    /// one as it lowers any degree past that.
    pub graph_degree: u32,
}

impl BinaryParams {
    /// NN-descent's iterations: Faiss's `GpuIndexCagraConfig::nn_descent_niter`
    /// default, which the service leaves.
    pub const NN_DESCENT_NITER: u32 = 20;

    /// The parameters for `doc_count` vectors of `dimension` bits and a
    /// request for `m`, as `FaissIndexBuildService.build_index` sets them
    /// for binary vectors.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Request`] for a count, dimension or m of 0, and
    /// [`Error::Bits`] for a dimension that is not a multiple of 8.
    pub fn new(doc_count: u32, dimension: u32, m: u32) -> Result<Self, Error> {
        if doc_count == 0 || dimension == 0 || m == 0 {
            return Err(Error::Request {
                doc_count,
                dimension,
                m,
            });
        }
        if !dimension.is_multiple_of(8) {
            return Err(Error::Bits {
                dimension: usize::try_from(dimension).unwrap_or(usize::MAX),
            });
        }
        Ok(Self {
            graph_degree: m.saturating_mul(BuildParams::GRAPH_DEGREE_PER_M),
        })
    }
}

/// `calculate_effective_m`: m lowered until the graph degree fits half the
/// candidates an IVF-PQ search of `n_probes` lists sees, and the vector
/// count less one; at least 1.
fn effective_m(m: u32, doc_count: u32, n_lists: u32, n_probes: u32) -> u32 {
    let n_lists = u64::from(n_lists.max(1));
    let doc_count = u64::from(doc_count);
    let candidates = u64::from(n_probes).min(n_lists) * doc_count / n_lists;
    let max_degree = (candidates / 2).min(doc_count - 1);
    let fitting = max_degree / u64::from(BuildParams::GRAPH_DEGREE_PER_M);
    // min(m, fitting) is at most m, a u32.
    u32::try_from(u64::from(m).min(fitting)).unwrap_or(m).max(1)
}

#[cfg(test)]
mod tests {
    use super::{BinaryParams, BuildParams, Metric};
    use crate::Error;

    #[test]
    fn keeps_m_for_binary_vectors() {
        // Where the float rule lowers m, here to 12 and 5, binary keeps it.
        assert_eq!(BinaryParams::new(100, 256, 16).unwrap().graph_degree, 64);
        assert_eq!(BinaryParams::new(40, 256, 16).unwrap().graph_degree, 64);
        assert_eq!(
            BinaryParams::new(1000, 8, u32::MAX).unwrap().graph_degree,
            u32::MAX
        );
    }

    #[test]
    fn refuses_bits_that_are_not_whole_bytes() {
        assert_eq!(
            BinaryParams::new(10, 12, 16),
            Err(Error::Bits { dimension: 12 })
        );
        assert!(matches!(
            BinaryParams::new(10, 0, 16),
            Err(Error::Request { .. })
        ));
        assert!(BinaryParams::new(0, 8, 16).is_err());
        assert!(BinaryParams::new(10, 8, 0).is_err());
    }

    #[test]
    fn lowers_m_for_a_small_count() {
        // 10 lists, all probed: a degree of at most half the 100 vectors, 50,
        // whose quarter is 12.
        let params = BuildParams::new(100, 64, 16, Metric::L2).unwrap();
        assert_eq!(
            (
                params.n_lists,
                params.n_probes,
                params.effective_m,
                params.graph_degree,
                params.pq_dim
            ),
            (10, 10, 12, 48, 16)
        );
    }

    #[test]
    fn probes_every_list_up_to_50_000_vectors() {
        let at = |doc_count| {
            let params = BuildParams::new(doc_count, 64, 256, Metric::L2).unwrap();
            assert_eq!(params.probes_every_list(), doc_count <= 50_000);
            (params.n_lists, params.n_probes, params.effective_m)
        };
        assert_eq!(at(1), (1, 1, 1));
        assert_eq!(at(1_000), (31, 31, 125));
        assert_eq!(at(50_000), (223, 223, 256));
        // Past it 5 of the lists, whose 1,121 candidates lower m again.
        assert_eq!(at(50_001), (223, 5, 140));
    }

    #[test]
    fn refuses_zeros() {
        assert!(matches!(
            BuildParams::new(0, 64, 16, Metric::L2),
            Err(Error::Request { .. })
        ));
        assert!(BuildParams::new(10, 0, 16, Metric::L2).is_err());
        assert!(BuildParams::new(10, 64, 0, Metric::L2).is_err());
    }
}
