//! What cuVS 26.08's IVF-PQ build, the first step of a float build's graph,
//! holds on the device, and what its index keeps through the search after
//! it.
//!
//! The index holds its rotation matrix, a float for each of the rotated
//! width's dimensions by each of the vector's, and its codebooks from its
//! construction on (`ivf_pq::build`). Its k-means trains on a share of the
//! vectors, copied to the device as floats. It then encodes every vector
//! (`extend`) a batch of rows at a time: the rows in their own type, read
//! from host memory, as floats and rotated, at most 65,536 rows, halved
//! until they fit the workspace. It takes a label for every vector first,
//! in the workspace if the workspace would hold the vectors whole with
//! their codes, ids and labels, and outside it otherwise. The codes and ids
//! it writes are the index's lists.

use crate::BuildParams;
use crate::cores::subspaces;
use crate::search::Dataset;

/// The most rows cuVS encodes at once (`kReasonableMaxBatchSize`).
const BATCH_ROWS: u64 = 65_536;

/// The fewest rows cuVS halves the batch to.
const FEWEST_BATCH_ROWS: u64 = 128;

/// The codes of a PQ codebook, 2 to the [`BuildParams::PQ_BITS`]: each of
/// a subspace's length in floats.
const CODEBOOK_CODES: u64 = 1 << BuildParams::PQ_BITS;

/// The bytes of a vector's id in a list (`IdxT`, `int64_t`).
const ID_BYTES: u64 = 8;

/// The bytes of a vector's list label.
const LABEL_BYTES: u64 = 4;

/// The bytes of a float.
const FLOAT_BYTES: u64 = 4;

/// The device memory cuVS's IVF-PQ build of `dataset` with `params` takes
/// at once, in bytes, at least, with a workspace of `workspace` bytes: its
/// index's rotation and codebooks ([`ivf_pq_index_bytes`] without the
/// lists), and the larger of the k-means' training set, as floats and,
/// while converting it, in its own type, and the lists with the vectors'
/// labels and a batch's buffers ([`ivf_pq_batch_rows`]).
#[must_use]
pub fn ivf_pq_build_bytes(params: &BuildParams, dataset: Dataset, workspace: u64) -> u64 {
    let (n, d, s) = sizes(dataset);
    let rotated = rotated_dimension(params.pq_dim, dataset.dimension);
    let converted = if s == FLOAT_BYTES {
        FLOAT_BYTES
    } else {
        FLOAT_BYTES + s
    };
    let training = trainset_rows(params, dataset)
        .saturating_mul(d)
        .saturating_mul(converted);
    let batch = ivf_pq_batch_rows(params, dataset, workspace).saturating_mul(
        d.saturating_mul(s + FLOAT_BYTES)
            .saturating_add(FLOAT_BYTES * rotated),
    );
    let encoding = lists_bytes(params, dataset)
        .saturating_add(LABEL_BYTES * n)
        .saturating_add(batch);
    held_bytes(params, dataset).saturating_add(training.max(encoding))
}

/// The device memory the IVF-PQ index of `dataset` built with `params`
/// holds through the search that seeds the graph, in bytes: its rotation
/// matrix, its codebooks, and its lists' codes, `pq_dim` bytes a vector,
/// and ids.
#[must_use]
pub fn ivf_pq_index_bytes(params: &BuildParams, dataset: Dataset) -> u64 {
    held_bytes(params, dataset).saturating_add(lists_bytes(params, dataset))
}

/// The rows cuVS's IVF-PQ build encodes at a time in a workspace of
/// `workspace` bytes: the vectors, at most 65,536, halved, to 128 at
/// fewest, until a row's values in their own type, as floats and rotated,
/// and an id, fit the workspace. Where the workspace would hold every
/// vector in its own type with its codes, id and label, it holds the
/// labels too, and the rows fit what is left. Where not even 128 rows fit,
/// cuVS encodes the vectors, at most 65,536, in device memory outside the
/// workspace.
#[must_use]
pub fn ivf_pq_batch_rows(params: &BuildParams, dataset: Dataset, workspace: u64) -> u64 {
    let (n, d, s) = sizes(dataset);
    let rotated = rotated_dimension(params.pq_dim, dataset.dimension);
    let row = d
        .saturating_mul(s + FLOAT_BYTES)
        .saturating_add(FLOAT_BYTES * rotated)
        .saturating_add(ID_BYTES);
    let whole = n.saturating_mul(
        d.saturating_mul(s)
            .saturating_add(u64::from(params.pq_dim) + ID_BYTES + LABEL_BYTES),
    );
    let free = if whole > workspace {
        workspace
    } else {
        workspace - LABEL_BYTES * n
    };
    let mut rows = n.min(BATCH_ROWS);
    while row.saturating_mul(rows) > free && rows > FEWEST_BATCH_ROWS {
        rows /= 2;
    }
    if row.saturating_mul(rows) > free {
        return n.min(BATCH_ROWS);
    }
    rows
}

/// The width cuVS rotates a vector of `dimension` to: its subspaces times
/// their length, at least the dimension.
pub(crate) fn rotated_dimension(pq_dim: u32, dimension: u32) -> u64 {
    let subspaces = u64::from(subspaces(pq_dim, dimension));
    u64::from(dimension).div_ceil(subspaces) * subspaces
}

/// The rows, dimension and value bytes of `dataset`.
fn sizes(dataset: Dataset) -> (u64, u64, u64) {
    (
        u64::from(dataset.rows),
        u64::from(dataset.dimension),
        u64::from(dataset.value_bytes),
    )
}

/// What the index holds from its construction on: its rotation matrix and
/// codebooks.
fn held_bytes(params: &BuildParams, dataset: Dataset) -> u64 {
    let rotated = rotated_dimension(params.pq_dim, dataset.dimension);
    let rotation = FLOAT_BYTES
        .saturating_mul(rotated)
        .saturating_mul(u64::from(dataset.dimension));
    rotation.saturating_add(FLOAT_BYTES * CODEBOOK_CODES * rotated)
}

/// What the index's lists hold: each vector's codes and id.
fn lists_bytes(params: &BuildParams, dataset: Dataset) -> u64 {
    u64::from(dataset.rows).saturating_mul(u64::from(params.pq_dim) + ID_BYTES)
}

/// The vectors the k-means trains on: a share of them, at least one a
/// list, taken as every so-many.
fn trainset_rows(params: &BuildParams, dataset: Dataset) -> u64 {
    let n = u64::from(dataset.rows);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a tenth of a u32 count, truncated as cuVS converts it"
    )]
    let share = (BuildParams::KMEANS_TRAINSET_FRACTION * n as f64) as u64;
    let every = (n / share.max(u64::from(params.n_lists)).max(1)).max(1);
    n / every
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Metric;

    fn params(rows: u32, dimension: u32) -> BuildParams {
        BuildParams::new(rows, dimension, 16, Metric::L2).unwrap()
    }

    fn floats(rows: u32, dimension: u32) -> Dataset {
        Dataset {
            rows,
            dimension,
            value_bytes: 4,
        }
    }

    /// The 4070's workspace: a quarter of the memory CUDA reports.
    const WORKSPACE: u64 = 8_585_216_000 / 4;

    #[test]
    fn encodes_a_small_segment_whole() {
        let p = params(2_000, 10_140);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(2_000, 10_140), WORKSPACE),
            2_000
        );
    }

    #[test]
    fn halves_a_batch_the_workspace_does_not_hold() {
        // 192,008 bytes a row: 42,000 rows take 8.1 GB, 10,500 of them 2.0.
        let p = params(42_000, 16_000);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(42_000, 16_000), WORKSPACE),
            10_500
        );
        // Past 65,536 vectors, from 65,536: 49,160 bytes a row at d 4,096.
        let p = params(100_000, 4_096);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(100_000, 4_096), WORKSPACE),
            32_768
        );
        let p = params(1_000_000, 128);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(1_000_000, 128), WORKSPACE),
            65_536
        );
    }

    #[test]
    fn keeps_a_batch_the_workspace_holds_once_the_labels_are_outside_it() {
        // 32,744 bytes a row: 65,536 rows take 2,145,910,784 bytes, which
        // the workspace holds, though not with 1M labels of 4 bytes. The
        // vectors, 11.6 GB with their codes, ids and labels, are more than
        // the workspace, so the labels are not in it.
        let p = params(1_000_000, 2_728);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(1_000_000, 2_728), WORKSPACE),
            65_536
        );
        // At 100,000 vectors the workspace would hold them with their
        // labels, so it holds the labels, and the batch is halved.
        let p = params(100_000, 2_728);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(100_000, 2_728), WORKSPACE),
            32_768
        );
    }

    #[test]
    fn encodes_outside_a_workspace_too_small_for_128_rows() {
        // 128 rows of 192,008 bytes take 24.6 MB, past a 1 MiB workspace.
        let p = params(1_000, 16_000);
        assert_eq!(ivf_pq_batch_rows(&p, floats(1_000, 16_000), 1 << 20), 1_000);
        let p = params(100_000, 16_000);
        assert_eq!(
            ivf_pq_batch_rows(&p, floats(100_000, 16_000), 1 << 20),
            65_536
        );
    }

    #[test]
    fn rotates_to_a_whole_number_of_subspaces() {
        // 1,024 subspaces of 5 dimensions, the last 4 of them padding.
        assert_eq!(rotated_dimension(1_024, 4_099), 5_120);
        assert_eq!(rotated_dimension(4_000, 16_000), 16_000);
    }

    #[test]
    fn trains_on_a_tenth_of_the_vectors() {
        assert_eq!(
            trainset_rows(&params(1_000_000, 128), floats(1_000_000, 128)),
            100_000
        );
        assert_eq!(trainset_rows(&params(2_000, 128), floats(2_000, 128)), 200);
        // Below 100 vectors a tenth is fewer than the lists: one a list,
        // every seventh of 50 for 7 lists.
        assert_eq!(trainset_rows(&params(50, 128), floats(50, 128)), 7);
    }

    #[test]
    fn holds_the_rotation_matrix_of_a_wide_vector() {
        // 1,024,000,000 bytes of rotation and 16,384,000 of codebooks.
        let p = params(1_000, 16_000);
        let index = ivf_pq_index_bytes(&p, floats(1_000, 16_000));
        assert_eq!(index, 1_024_000_000 + 16_384_000 + 1_000 * (4_000 + 8));
        // Then a batch of all 1,000 rows: 192 MB.
        let build = ivf_pq_build_bytes(&p, floats(1_000, 16_000), WORKSPACE);
        assert_eq!(build, index + 4 * 1_000 + 1_000 * 192_000);
    }
}
