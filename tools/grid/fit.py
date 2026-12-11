"""Fits the models a forecast of a job starts from to the grid's builds
(run_grid.py's runs.json) and the CPU reference (cpu_hnsw.py's cpu.json):
each stage's seconds, the index file's size, the device memory a build
takes at its peak, and the CPU build's seconds per thread count. The fit
leaves out the grid's 250,000- and 750,000-vector builds and the CPU's
500,000-vector ones, and reports its error on them: they test it between
the points it saw. The build's seconds are fitted to RUNS_DIR/m-runs.json's
builds at m 64 to 192 as well, leaving out the 250,000-vector ones alike.
Writes OUT/fits.json.

  python tools/grid/fit.py RUNS_DIR OUT
  python tools/grid/fit.py binary RUNS_DIR OUT
  python tools/grid/fit.py small RUNS_DIR OUT

The second fits the binary build's models instead, to RUNS_DIR/
binary-runs.json and binary-cpu.json, and its seconds to
binary-m-runs.json's builds at m 64 to 192 as well, scores the float
transfer models of RUNS_DIR/fits.json on those builds, and writes
OUT/binary-fits.json: see binary_main. The third fits the build's models
for at most 50,000 vectors, whose search probes every IVF-PQ list, to
RUNS_DIR/small-runs.json, small-tight.json, small-m.json and
small-m-runs.json, and writes OUT/small-fits.json: see small_main.

The terms, from docs/params.md: n vectors of dimension d, s bytes a value
(4, 2 for fp16, 1 for byte), graph degree g = 4m, or less where the service
lowers m for the vectors' candidates (ivf_pq_params). The IVF-PQ build's
k-means runs on n/10 vectors over sqrt(n) lists, and its search probes 5
lists of about sqrt(n) vectors for each of n queries (past 50,000 vectors,
as all of the grid's), so both cost about n^1.5 d; the graph's optimization
costs about n g^2; moving the vectors to the device n d s. A byte build
takes about as long as a float one, so the build's time counts a byte value
as 4 bytes (build_size), as knn-builder's cost model does. Past degree 256,
m 64, the build takes longer by about n ((g/256)^4 - 1) (wide).

That search is slow where its g + 1 candidates are more than the 128 its
kernel can select as it computes the distances (cuVS's
compute_similarity_select), and its lookup table (pq_dim x 256 fp32 values,
pq_dim = d/4) does not fit a block's shared memory: the distances then go
out to device memory and back. On the RTX 4070 (101,376 bytes a block)
that is m 32 and up from d 392 in L2, which of the grid's shapes only d 768
at m 32 is; its build takes 5.2 times what it takes at m 16 at 1M vectors.
The `n^1.5 d, slow search` term is gated on that measured case.

The device peak is the larger of two phases: the IVF-PQ build and search
(what cuVS allocates for the build, ivf_floor: the rotation matrix and
codebooks, and the larger of the k-means' training set and the encoding,
the lists with a batch of at most BATCH_ROWS of the vectors, which the
build reads from host memory a batch at a time, in their own type, as
floats and rotated; and terms in d and n d, fitted) and the graph's
optimization (the graph, n g 4 bytes, and a buffer of g ids for at most a
fixed number of rows). The dataset is never on the device whole. What must
be on the device is a floor the fit adds to: what cuVS allocates in the
first phase, the finished graph in the second, so no job is forecast to
take less than those, however far past the grid it is. A build's peak is the
larger of its 5 ms sample and, where RUNS_DIR/tight.json has one
(tight_peaks.py), its reading as often as the free memory can be read,
which the briefest builds need.
The phase that a build peaks in is found by fitting each phase to the
builds it bounds, in turn, until no build changes phase; the row cap of
the optimization buffer is the candidate that fits best, and fits.json
gives the range of caps that fit within 1% of it, which says how well the
grid pins the cap down.

Each linear model is a sum of non-negative terms, chosen among its terms
by least squares on relative error, so a small job counts as much as a
large one.
"""

import collections
import itertools
import json
import math
import pathlib
import sys

import numpy as np

GPU_HELD_OUT = (250_000, 750_000)
CPU_HELD_OUT = 500_000
MIB = 1 << 20


def shape_of(record):
    shape = record["shape"]
    n, d = shape["doc_count"], shape["dimension"]
    s = {"<f4": 4, "<f2": 2, "<i1": 1}[shape["blob_dtype"]]
    return n, d, s, ivf_pq_params(n, d, shape["m"])[2]


def build_size(s):
    """Bytes a value as the build's time counts it: a byte one as a float
    one, which it builds as fast as."""
    return 4 if s == 1 else s


def slow_search(d, g):
    """The slow search on the grid's shapes: its only one where the kernel
    neither selects the candidates nor keeps its lookup tables in shared
    memory, as knn-gpu's Cores::search_kernel finds, is d 768 at m 32."""
    return d == 768 and g == 128


# Past this degree, m 64, a build takes longer by about n ((g/256)^4 - 1)
# times a constant, fitted to builds at m 80 to 256 (small-m-runs.json) and
# at m 128 and 192 (m-runs.json, binary-m-runs.json); at m 64 the other
# terms come within 20%.
# Far past it, that is about 1e-15 n g^4 seconds on the RTX 4070. cuVS's
# pruning of the graph would explain it: it makes about n g^3 comparisons,
# and its blocks keep 32 bytes a degree in shared memory, so that past about
# 256 fewer of them fit on a core.
WIDE = 256


def wide(n, g):
    return n * max((g / WIDE) ** 4 - 1.0, 0.0)


TERMS = {
    "download_seconds": lambda n, d, s, g: {"1": 1.0, "n d s": n * d * s, "n": n},
    "build_seconds": lambda n, d, s, g: {
        "1": 1.0,
        "n d s": n * d * build_size(s),
        "n^1.5 d": n**1.5 * d,
        "n g^2": n * g * g,
        "n^1.5 d, slow search": n**1.5 * d if slow_search(d, g) else 0.0,
        "n max((g/256)^4 - 1, 0)": wide(n, g),
    },
    "file_bytes": lambda n, d, s, g: {"1": 1.0, "n d s": n * d * s, "n g": n * g, "n": n},
    "upload_seconds": lambda n, d, s, g: {"1": 1.0, "n d s": n * d * s, "n g": n * g, "n": n},
}

OBSERVED = {
    "download_seconds": lambda r: r["seconds"]["download"],
    "build_seconds": lambda r: r["seconds"]["build"],
    "file_bytes": lambda r: r["file_size"],
    "upload_seconds": lambda r: r["seconds"]["upload"],
}


# The most rows of vectors the IVF-PQ build encodes at once
# (kReasonableMaxBatchSize): where a float build and an fp16 one of the same
# shape both peak in that phase, they peak exactly this many rows of d
# values times the 2 bytes between them apart (48 MiB at d 384, 96 MiB at
# d 768). A build of fewer vectors encodes them all at once, and one whose
# batch would not fit the workspace halves it (ivf_batch_rows).
BATCH_ROWS = 65_536
# The fewest rows cuVS halves the batch to.
FEWEST_BATCH_ROWS = 128


def rotation_dim(d):
    """The width cuVS rotates a vector to: its subspaces times their
    length, at least d."""
    sub = subspaces(d // 4, d)
    return -(-d // sub) * sub


def ivf_batch_rows(n, d, s, workspace):
    """The rows cuVS encodes at a time: at most BATCH_ROWS, halved until
    their buffers fit the workspace. A row takes its values in their own
    type, read from host memory, the same as floats and rotated, and an id.
    Where the workspace would hold the n vectors in their own type with
    their codes, ids and labels, it holds the labels too, and the rows fit
    what is left. Where not even FEWEST_BATCH_ROWS fit, it encodes the
    vectors, at most BATCH_ROWS, in device memory outside the workspace."""
    row = d * s + 4 * (d + rotation_dim(d)) + 8
    free = workspace if n * (d * s + d // 4 + 12) > workspace else workspace - 4 * n
    rows = min(n, BATCH_ROWS)
    while row * rows > free and rows > FEWEST_BATCH_ROWS:
        rows //= 2
    if row * rows > free:
        return min(n, BATCH_ROWS)
    return rows


def trainset_rows(n):
    """The vectors cuVS trains the IVF-PQ lists on: a tenth of them, at
    least one a list, taken as every so-many."""
    lists = int(math.sqrt(n))
    ratio = max(1, n // max(int(0.1 * n), lists))
    return n // ratio


def ivf_phase(n, d, s, g, cap):
    return {"1": 1.0, "d": float(d), "n d": n * d}


# The codes a PQ codebook holds (2^pq_bits), each of a subspace's length in
# floats.
CODEBOOK = 256


def index_floor(d):
    """What the IVF-PQ index holds from its construction on: its rotation
    matrix and codebooks."""
    rot = rotation_dim(d)
    return 4 * rot * d + 4 * CODEBOOK * rot


def lists_floor(n, d):
    """What the IVF-PQ index's lists hold of n vectors: their PQ codes,
    pq_dim bytes a vector at 8 bits, and ids, 8 bytes each."""
    return n * (d // 4 + 8)


def ivf_floor(n, d, s, g, workspace=None):
    """What the IVF-PQ build must hold at once, in `workspace` (the most a
    build plans by when absent): its index's rotation and codebooks, and
    either the k-means' training set, as floats and, while converting it,
    in its own type, or the lists, the vectors' labels and a batch's
    buffers."""
    workspace = WORKSPACE if workspace is None else workspace
    rot = rotation_dim(d)
    train = trainset_rows(n)
    training = train * d * (4 if s == 4 else 4 + s)
    rows = ivf_batch_rows(n, d, s, workspace)
    encoding = lists_floor(n, d) + 4 * n + rows * (d * s + 4 * (d + rot))
    return index_floor(d) + max(training, encoding)


def graph_phase(n, d, s, g, cap):
    return {"1": 1.0, "n g": n * g, "min(n, rows) g": min(n, cap) * g}


def graph_floor(n, d, s, g):
    # The finished graph: g uint32 ids a vector.
    return 4 * n * g


PHASES = ((ivf_phase, ivf_floor), (graph_phase, graph_floor))

# cuVS prunes the graph this many rows at a time (kOptimizeBatchSize).
PRUNED_ROWS = 262_144


def pruning_workspace(n, g):
    """What cuVS's pruning of a graph of n vectors to g neighbors takes, in
    bytes, as knn-gpu's pruning_workspace counts it: the pruned graph a
    batch of rows at a time, two batches past one, and a count of reverse
    edges for every vector. The graph phase is at least the graph and this,
    which the fitted terms count too few of between 262,144 and 500,000
    vectors, where no build was measured."""
    n, g = int(n), max(1, min(int(g), int(n) - 1))
    batch = min(n, PRUNED_ROWS)
    return allocated(4 * n) + (2 if n > batch else 1) * allocated(4 * batch * g)


def cpu_terms(n, d):
    # An HNSW insertion visits about log n nodes, each a distance over d
    # values and the graph bookkeeping around it, which d does not change.
    return {
        "1": 1.0,
        "n log2(n)": n * math.log2(n),
        "n log2(n) d": n * math.log2(n) * d,
    }


def fit(rows, ys, scales=None):
    """The non-negative least-squares fit on error relative to `scales`
    (the values themselves when absent): the subset of terms whose
    least-squares coefficients are all non-negative with the least squared
    relative error (for this few terms, trying every subset finds the
    non-negative optimum)."""
    names = list(rows[0])
    x = np.array([[row[t] for t in names] for row in rows])
    y = np.array(ys, dtype=float)
    w = 1.0 / np.array(scales if scales is not None else ys, dtype=float)
    best = None
    for k in range(1, len(names) + 1):
        for subset in itertools.combinations(range(len(names)), k):
            a = x[:, subset] * w[:, None]
            if not a.any(axis=0).all():
                continue
            coef, *_ = np.linalg.lstsq(a, y * w, rcond=None)
            if (coef < 0).any():
                continue
            error = float(((a @ coef - y * w) ** 2).sum())
            if best is None or error < best[0]:
                best = (error, {names[i]: float(c) for i, c in zip(subset, coef)})
    # No term fits with a non-negative coefficient: nothing to add.
    return best[1] if best else {}


def predict(model, row):
    return sum(c * row.get(t, 0.0) for t, c in model.items())


def errors(predicted, ys):
    relative = [p / y - 1.0 for p, y in zip(predicted, ys)]
    if not relative:
        return None
    return {
        "points": len(relative),
        "median_abs": round(float(np.median(np.abs(relative))), 4),
        "max_abs": round(float(np.max(np.abs(relative))), 4),
        "most_under": round(float(min(relative)), 4),
    }


def linear(terms, observe, train, held):
    model = fit([terms(*shape_of(r)) for r in train], [observe(r) for r in train])

    def score(records):
        return errors(
            [predict(model, terms(*shape_of(r))) for r in records], [observe(r) for r in records]
        )

    return {"terms": model, "train": score(train), "held_out": score(held)}


def phase_peak(models, which, shape, cap, floored=True):
    """A phase's peak as fitted; the graph phase at least the graph and its
    pruning where `floored`, as a forecast counts it. The fit assigns the
    builds to phases by the fitted terms alone, which are all it fits."""
    terms, floor = PHASES[which]
    peak = floor(*shape) + predict(models[which], terms(*shape, cap))
    if which == 1 and floored:
        n, d, s, g = shape
        peak = max(peak, graph_floor(n, d, s, g) + pruning_workspace(n, g))
    return peak


def device_fit(train, cap):
    """The two-phase device model for one row cap: the phases' models and
    their squared relative error on `train`."""
    over = [r["device"]["peak_bytes"] for r in train]
    # Start from the phases' rough sizes (the IVF-PQ build's floor, the
    # graph's buffer as large as the graph), then alternate.
    phase = [
        int(2 * graph_floor(*shape) > ivf_floor(*shape))
        for shape in map(shape_of, train)
    ]
    models = [{}, {}]
    for _ in range(20):
        for which, (terms, floor) in enumerate(PHASES):
            mine = [(r, o) for r, o, p in zip(train, over, phase) if p == which]
            if mine:
                # What the floor leaves, relative to the build's whole peak.
                models[which] = fit(
                    [terms(*shape_of(r), cap) for r, _ in mine],
                    [o - floor(*shape_of(r)) for r, o in mine],
                    [r["device"]["peak_bytes"] for r, _ in mine],
                )
        new = [
            int(
                phase_peak(models, 1, shape_of(r), cap, floored=False)
                > phase_peak(models, 0, shape_of(r), cap)
            )
            for r in train
        ]
        if new == phase:
            break
        phase = new
    predicted = [device_peak(models, r, cap) for r in train]
    error = sum((p / r["device"]["peak_bytes"] - 1.0) ** 2 for p, r in zip(predicted, train))
    return error, models


def device_peak(models, record, cap):
    shape = shape_of(record)
    return max(phase_peak(models, w, shape, cap) for w in (0, 1))


def device(train, held):
    caps = range(100_000, 2_000_001, 20_000)
    fitted = [device_fit(train, cap) + (cap,) for cap in caps]
    error, models, cap = min(fitted, key=lambda f: f[0])
    near = [c for e, _, c in fitted if e <= error * 1.01]
    ys = lambda rs: [r["device"]["peak_bytes"] for r in rs]  # noqa: E731
    return {
        "model": "max(rotation and codebooks + max(training set, lists + labels + batch)"
        " + IVF-PQ phase, 4 n g + graph phase)",
        "ivf_pq_phase": models[0],
        "graph_phase": models[1],
        "rows": cap,
        "rows_within_1_percent": [min(near), max(near)],
        "train": errors([device_peak(models, r, cap) for r in train], ys(train)),
        "held_out": errors([device_peak(models, r, cap) for r in held], ys(held)),
    }


# The binary build, NN-descent in Hamming distance, with d counting bits: the
# NN-descent iterations compare a node with pairs of its g candidates, each
# comparison over d bits, so about n g^2 d; the graph's optimization n g^2;
# the dataset copy n d / 8 bytes.
BINARY_TERMS = {
    "build_seconds": lambda n, d, g: {
        "1": 1.0,
        "n d": n * d,
        "n g": n * g,
        "n g^2": n * g * g,
        "n g^2 d": n * g * g * d,
        "n max((g/256)^4 - 1, 0)": wide(n, g),
    },
    "file_bytes": lambda n, d, g: {"1": 1.0, "n d / 8": n * d / 8, "n g": n * g, "n": n},
}


def binary_shape(record):
    shape = record["shape"]
    return shape["doc_count"], shape["dimension"], 4 * shape["m"]


# The binary build's device peak: the dataset, d / 8 bytes a vector, held
# throughout, and the larger of two phases. NN-descent holds a copy of the
# dataset and its graph of g ids a vector, its floor; the graph's
# optimization the finished graph and, as for float, a buffer of g ids over
# at most a fixed number of rows.
def nn_descent_phase(n, d, g, cap):
    return {"1": 1.0, "n": n, "n g": n * g}


def nn_descent_floor(n, d, g):
    return n * d / 8 + 4 * n * g


def binary_graph_phase(n, d, g, cap):
    return {"1": 1.0, "n g": n * g, "min(n, rows) g": min(n, cap) * g}


def binary_graph_floor(n, d, g):
    return 4 * n * g


BINARY_PHASES = ((nn_descent_phase, nn_descent_floor), (binary_graph_phase, binary_graph_floor))


def binary_phase_peak(models, which, shape, cap, floored=True):
    """As phase_peak, for a binary build's two phases."""
    terms, floor = BINARY_PHASES[which]
    peak = floor(*shape) + predict(models[which], terms(*shape, cap))
    if which == 1 and floored:
        n, d, g = shape
        peak = max(peak, binary_graph_floor(n, d, g) + pruning_workspace(n, g))
    return peak


def binary_device_peak(models, record, cap):
    n, d, g = shape = binary_shape(record)
    return n * d / 8 + max(binary_phase_peak(models, w, shape, cap) for w in (0, 1))


def binary_device_fit(train, cap):
    """The two phases' models for one row cap, fitted in turn to the builds
    each bounds until none changes phase, as `device_fit` does for float;
    and their squared relative error."""
    over = [r["device"]["peak_bytes"] - binary_shape(r)[0] * binary_shape(r)[1] / 8 for r in train]
    # Start from the floors: the phase whose floor is larger.
    phase = [
        int(binary_graph_floor(*binary_shape(r)) + 4 * min(binary_shape(r)[0], cap) * binary_shape(r)[2]
            > nn_descent_floor(*binary_shape(r)))
        for r in train
    ]
    models = [{}, {}]
    for _ in range(20):
        for which, (terms, floor) in enumerate(BINARY_PHASES):
            mine = [(r, o) for r, o, p in zip(train, over, phase) if p == which]
            if mine:
                models[which] = fit(
                    [terms(*binary_shape(r), cap) for r, _ in mine],
                    [o - floor(*binary_shape(r)) for r, o in mine],
                    [r["device"]["peak_bytes"] for r, _ in mine],
                )
        new = [
            int(
                binary_phase_peak(models, 1, binary_shape(r), cap, floored=False)
                > binary_phase_peak(models, 0, binary_shape(r), cap)
            )
            for r in train
        ]
        if new == phase:
            break
        phase = new
    error = sum(
        (binary_device_peak(models, r, cap) / r["device"]["peak_bytes"] - 1.0) ** 2 for r in train
    )
    return error, models


def binary_device(train, held):
    caps = range(100_000, 2_000_001, 20_000)
    fitted = [binary_device_fit(train, cap) + (cap,) for cap in caps]
    error, models, cap = min(fitted, key=lambda f: f[0])
    near = [c for e, _, c in fitted if e <= error * 1.01]
    ys = lambda rs: [r["device"]["peak_bytes"] for r in rs]  # noqa: E731
    return {
        "model": "n d / 8 + max(n d / 8 + 4 n g + NN-descent phase, 4 n g + graph phase)",
        "nn_descent_phase": models[0],
        "graph_phase": models[1],
        "rows": cap,
        "rows_within_1_percent": [min(near), max(near)],
        "train": errors([binary_device_peak(models, r, cap) for r in train], ys(train)),
        "held_out": errors([binary_device_peak(models, r, cap) for r in held], ys(held)),
    }


def binary_main(runs_dir, out):
    """The binary build's models, fitted to the grid-binary builds less
    the 250,000- and 750,000-vector ones, and scored on those: its build
    seconds, its file's size, and its device peak, the dataset and the
    graph plus fitted terms. The build's seconds are fitted to
    binary-m-runs.json's builds as well, at m 64 to 192, leaving out the
    250,000-vector ones alike. The download and upload are the float
    models' (a binary blob is d / 8 bytes a vector), scored here. The CPU
    build, Faiss's binary HNSW, is fitted per thread count, leaving out
    the 500,000-vector builds."""
    runs = json.loads((runs_dir / "binary-runs.json").read_text())
    wider = json.loads((runs_dir / "binary-m-runs.json").read_text())

    def split(records):
        builds = [
            r
            for r in records
            if r["task_status"] == "COMPLETED_INDEX_BUILD" and r["shape"]["doc_count"] >= 100_000
        ]
        return (
            builds,
            [r for r in builds if r["shape"]["doc_count"] not in GPU_HELD_OUT],
            [r for r in builds if r["shape"]["doc_count"] in GPU_HELD_OUT],
        )

    builds, train, held = split(runs)
    _, wider_train, wider_held = split(wider)
    fits = {
        "failed_builds": [
            {"input": r["input"], "m": r["shape"]["m"], "error": r["error_message"]}
            for r in runs + wider
            if r["task_status"] != "COMPLETED_INDEX_BUILD"
        ]
    }
    for target, terms in BINARY_TERMS.items():
        fitted, scored = train, held
        if target == "build_seconds":
            fitted, scored = train + wider_train, held + wider_held
        model = fit(
            [terms(*binary_shape(r)) for r in fitted], [OBSERVED[target](r) for r in fitted]
        )

        def score(records, model=model, terms=terms, target=target):
            return errors(
                [predict(model, terms(*binary_shape(r))) for r in records],
                [OBSERVED[target](r) for r in records],
            )

        fits[target] = {"terms": model, "train": score(fitted), "held_out": score(scored)}

    fits["device_peak_bytes"] = binary_device(train, held)

    # The float models of the transfers, on a blob of d / 8 bytes a vector.
    float_fits = json.loads((runs_dir / "fits.json").read_text())
    for target in ("download_seconds", "upload_seconds"):
        float_terms = TERMS[target]
        fits[target] = {
            "float_model": errors(
                [
                    predict(float_fits[target]["terms"], float_terms(n, d, 1 / 8, g))
                    for n, d, g in map(binary_shape, builds)
                ],
                [OBSERVED[target](r) for r in builds],
            )
        }

    cpu_path = runs_dir / "binary-cpu.json"
    if cpu_path.exists():
        fits.update(cpu_fits(json.loads(cpu_path.read_text())))
    out.mkdir(parents=True, exist_ok=True)
    (out / "binary-fits.json").write_bytes((json.dumps(fits, indent=1) + "\n").encode())
    print(json.dumps(fits, indent=1))


# A build of at most 50,000 vectors probes every list. For each vector and
# list its search writes a lookup table of 256 d / 4 entries, so n p d over
# the p = sqrt(n) lists, then goes through every vector's codes, n^2, and
# keeps the best g + 1: in the kernel that computes the distances while they
# are at most 128 (fused), else over all n distances, written out to device
# memory. With more than 128 and a lookup table too large for a block's
# shared memory, the search is the slow one of the grid. The fewest vectors
# take longer than a few more do: at m 16, 1,000 of dimension 1,536 took
# 3.5 s and 5,000 took 2.3 s. Builds outside the grid put the step between
# 2,650 and 2,750 vectors; why is not known.
SMALL_HELD_OUT = 35_000
FEW = 2_700
FUSED_TOP_K = 128
SHARED = 101_376  # a block's shared memory on the RTX 4070


def slow_small(d, g):
    """Neither the candidates nor the lookup table fit: the slow search. A
    gate on the grid's shapes, where it agrees with the kernel search_plan
    finds (not fused, its tables in device memory): the kernel's own bound
    is d 392 in L2 and 385 in inner product, this one's 390."""
    return g + 1 > FUSED_TOP_K and d * 260 > SHARED


def small_terms(n, d, s, g):
    p = int(math.sqrt(n))
    slow = slow_small(d, g)
    return {
        "1": 1.0,
        "d": float(d),
        "d, few": float(d) if n < FEW else 0.0,
        "n p d": n * p * d,
        "n^2": float(n * n),
        "n p g": n * p * g,
        "n p d, fused": n * p * d if g + 1 <= FUSED_TOP_K else 0.0,
        "n p d, slow search": n * p * d if slow else 0.0,
        "n^2 d, slow search": n * n * d if slow else 0.0,
        "n max((g/256)^4 - 1, 0)": wide(n, g),
    }


# The IVF-PQ search that seeds the graph, as knn-gpu's SearchPlan plans it on
# the RTX 4070 (crates/knn-gpu/src/search.rs, the kernel as cores.rs's
# Cores::search_kernel chooses it): cuVS 26.08 searches a batch of rows at a
# time, each in chunks of queries, and sizes both by the workspace. Each
# chunk's kernel keeps its lookup tables in shared memory or in device
# memory, and writes its candidates to a buffer they are selected from. The
# 4070's cores are of compute capability 8.9, which runs the kernel compiled
# for 8.6, with the registers below; every grid shape plans alike in 2 GiB
# and in the 4070's own workspace, a quarter of its memory.
CORES = 36
CORE_THREADS = 1_536
CORE_BLOCKS = 24
CORE_SHARED = 102_400
RESERVED = 1_024  # the shared memory the driver takes for each block
CARVEOUTS = (0, 8, 16, 32, 64, 100)  # the KiB a core's shared memory can be
GRANULARITY = 128  # the unit a block's shared memory is allocated in
# The registers a thread of the search kernel takes, for L2 and inner
# product, at each capacity of the fused kernel's queues (0 where it does not
# fuse), for its three variants: the fast one, the one without the
# differences from a list's center, the one with its tables in device memory.
CAPACITIES = (0, 8, 16, 32, 64, 128)
REGISTERS = {
    "l2": ((39, 40, 40), (46, 47, 56), (46, 47, 56), (46, 48, 48), (40, 40, 48), (48, 48, 48)),
    "ip": ((40, 40, 40), (40, 40, 56), (48, 44, 56), (48, 48, 48), (40, 40, 48), (47, 47, 48)),
}
TARGET_OCCUPANCY = 0.75
QUERIES = 4_096
WORKSPACE = 2 << 30
ROOM_STEP = 1 << 20

Kernel = collections.namedtuple("Kernel", "fused tables")
Chunk = collections.namedtuple("Chunk", "queries fused tables buffer selection")
Plan = collections.namedtuple("Plan", "rows candidates probes chunks added peak")


def round_up(x, unit):
    return -(-x // unit) * unit


def power_of_two_above(x):
    """The smallest power of two at least x, for x of at least 1."""
    return 1 << (x - 1).bit_length()


def ivf_pq_params(n, d, m):
    """The service's lists, probes, graph degree and pq_dim (BuildParams)."""
    lists = int(math.sqrt(n))
    probes = max(lists, 1) if n <= 50_000 else 5
    candidates = min(probes, max(lists, 1)) * n // max(lists, 1)
    fitting = min(candidates // 2, n - 1) // 4
    return lists, probes, 4 * max(min(m, fitting), 1), d // 4


def subspaces(pq_dim, d):
    """cuVS's PQ subspaces: pq_dim, or its own choice where that is 0."""
    if pq_dim > 0:
        return pq_dim
    halved = d // 2 if d >= 128 else d
    rounded = halved // 32 * 32
    if rounded:
        return rounded
    return 1 << (halved.bit_length() - 1) if halved else 1


def search_kernel(lists, probes, pq_dim, metric, d, queries, k):
    """The kernel cuVS runs for a chunk of `queries` queries on the 4070:
    whether it selects their candidates, and the bytes of its lookup tables
    in device memory; None where no variant fits."""
    lists = max(lists, 1)
    probes = min(probes, lists)
    blocks = queries * probes
    fused = k <= FUSED_TOP_K and blocks > 16
    sub = subspaces(pq_dim, d)
    rotated = -(-d // sub) * sub
    differences = (4 if metric == "l2" else 8) * rotated
    capacity = power_of_two_above(k) if fused else 0
    coresidency = 1 + (queries - 1) * probes // (2 * lists)
    table = (4 * sub) << 8
    subwarp = min(power_of_two_above(k), 32)

    def shared(variant, threads):
        kept, diff = ((table, differences), (table, 0), (0, differences))[variant]
        if not fused:
            return kept + diff
        values = -(-(threads // subwarp) // 2) * 4 * k
        return max(round_up(values, 256) + values, kept + max(diff, 8 * threads))

    def carveout_size(size):
        return next((kib << 10 for kib in CARVEOUTS if kib << 10 >= size), size)

    def carveout(block):
        block = round_up(block, 128)
        top = max(100 * CORE_SHARED * block - (block - 1) * RESERVED, 0)
        return top // (CORE_SHARED * (block + RESERVED))

    def occupancy(registers, threads, dynamic, percent):
        """The blocks a core runs, the share of its threads and of its shared
        memory they take."""
        warps = -(-threads // 32)
        by_warps = CORE_THREADS // 32 // warps
        per_warp = round_up(registers * 32, 256)
        fits = registers <= 255 and per_warp * round_up(warps, 4) <= 65_536
        by_registers = 65_536 // 4 // per_warp * 4 // warps if fits else 0
        allocated = round_up(RESERVED + dynamic, GRANULARITY)
        preferred = carveout_size(percent * CORE_SHARED // 100)
        core = preferred if preferred >= allocated else carveout_size(allocated)
        count = min(by_warps, by_registers, core // allocated, CORE_BLOCKS)
        return (
            count,
            count * threads / CORE_THREADS,
            round_up(dynamic, 128) * count / CORE_SHARED,
        )

    def prefers(variant, candidate, current):
        if variant == 2:
            return candidate[1] >= min(1.0, current[1] / TARGET_OCCUPANCY)
        if coresidency >= candidate[0]:
            return candidate[1] >= min(TARGET_OCCUPANCY, current[1])
        return candidate[1] > current[1] or (
            candidate[1] == current[1] and 7 * candidate[0] * CORES <= blocks
        )

    smallest = 32
    while CORE_BLOCKS * smallest < CORE_THREADS and smallest < CORE_THREADS:
        smallest *= 2
    while blocks * smallest < CORES * CORE_THREADS and smallest < 1_024:
        smallest *= 2
    while queries * smallest < CORE_THREADS and smallest < 1_024:
        smallest *= 2

    registers = REGISTERS[metric][CAPACITIES.index(capacity)]
    chosen = None
    for variant in range(3):
        if shared(variant, 32) > SHARED:
            continue
        percent = carveout(shared(variant, 32))
        per_warp = round_up(registers[variant] * 32, 256)
        threads = min(65_536 // per_warp * 32, 1_024) // 256 * 256
        if shared(variant, threads) > SHARED:
            continue
        current = occupancy(registers[variant], threads, shared(variant, threads), percent)
        if current[0] == 0:
            continue
        smaller = smallest
        while smaller * 2 < threads:
            smaller *= 2
        if smaller < threads:
            while smaller >= smallest:
                candidate = occupancy(
                    registers[variant], smaller, shared(variant, smaller), percent
                )
                if prefers(variant, candidate, current):
                    current = candidate
                smaller //= 2
        if chosen is not None and not (
            chosen[0][1] < current[1] * TARGET_OCCUPANCY and chosen[0][2] >= current[2]
        ):
            break
        tables = min(blocks, current[0] * CORES) * table if variant == 2 else 0
        chosen = (current, Kernel(fused, tables))
        if current[1] >= TARGET_OCCUPANCY:
            break
    return chosen[1] if chosen else None


def allocated(size):
    """`size` bytes as RAFT's workspace counts them."""
    return round_up(size, 256)


def parts(total, size):
    full = min(total, size)
    rest = total % size if total > size else 0
    return [part for part in (full, rest) if part > 0]


def selection(rows, length, k):
    """The bytes RAFT's selection of k of `length` values in each of `rows`
    rows takes besides its input and output: a warp sort's up to 256, else
    a radix selection's, with counters of 640 bytes a row where it runs
    several blocks on one."""
    if k <= 256:
        return 2 * allocated(4 * k * max(rows, CORES * CORE_BLOCKS))
    waves = 10 * CORES * max(min(CORE_THREADS // 512, CORE_BLOCKS), 1)
    buffered = length // 32 // 64 * 64
    one_block = allocated(min(waves, rows) * buffered * 16)
    if length <= 32 * 512:
        return one_block
    chunk = min(max(waves * 32 * 512 // length, 1), max(rows, 1))
    multi_block = (
        allocated(640 * chunk) + allocated(4 * 2_048 * chunk) + allocated(chunk * buffered * 16)
    )
    return max(one_block, multi_block)


def search_plan(n, d, m, metric, s, workspace=WORKSPACE):
    """How cuVS batches the search of n vectors of d values of s bytes for a
    request of `m` in `metric` ("l2" or "ip") on the 4070, as knn-gpu's
    SearchPlan::new plans it in `workspace`: its rows and candidates, each
    size of chunk with its kernel, buffer and selection, and the room it
    adds to the workspace, at least what the pruning of the graph after it
    takes past the workspace; None where no kernel fits. Only for a build that
    probes every list, as every grid build it plans does: its queries' lists
    then hold all n vectors, where SearchPlan::new takes the room for any
    number they could hold."""
    lists, probes, degree, pq_dim = ivf_pq_params(n, d, m)
    lists = max(lists, 1)
    probes = min(probes, lists)
    if probes < lists:
        raise ValueError(f"{n} vectors probe {probes} of {lists} lists")
    sub = subspaces(pq_dim, d)
    k = min(degree + 1, n)
    top_k = min(degree + 1, n)
    rotated = -(-d // sub) * sub
    extended = round_up(d + 1, 8)
    samples = round_up(n, 128)

    def rows_of(limit):
        row_bytes = s * d + 12 * k + 12 * top_k
        ratio = limit // (QUERIES * row_bytes)
        if ratio >= 5:
            rows = QUERIES
        else:
            rows = QUERIES * ratio // 5
            if rows < 512:
                return QUERIES, 0
        arrays = (
            allocated(4 * rows * k)
            + allocated(8 * rows * k)
            + allocated(4 * rows * top_k)
            + allocated(8 * rows * top_k)
            + allocated(min(rows, n) * d * s)
        )
        return rows, arrays

    def fuses(queries):
        return k <= FUSED_TOP_K and queries * probes > 16

    def chunk_queries(outer, share):
        queries = outer
        blocks = 2 * CORES
        per_batch = blocks // outer
        # In single precision, as cuVS weighs it.
        filled = np.float32(per_batch * outer) / np.float32(blocks)
        if per_batch > 1 or (per_batch == 1 and float(filled) < 0.6):
            fewer = blocks // (per_batch + 1)
            if filled < np.float32((per_batch + 1) * fewer) / np.float32(blocks):
                queries = fewer

        def planned(q):
            return q * (32 * probes + (12 * k * probes if fuses(q) else 4 * samples))

        if planned(queries) <= share:
            return queries
        smaller = power_of_two_above(queries)
        while smaller > 1 and planned(smaller) > share:
            smaller //= 2
        return smaller

    def chunk(queries):
        kernel = search_kernel(lists, probes, pq_dim, metric, d, queries, k)
        if kernel is None:
            return None
        if kernel.fused:
            length = probes * k
            buffer = 2 * allocated(4 * queries * length)
        else:
            length = samples
            buffer = allocated(4 * queries * samples)
        chosen = selection(queries, length, k)
        pairs = queries * probes
        ids = allocated(4 * pairs)
        results = allocated(4 * queries * k)
        held = allocated(4 * queries) + ids + buffer + results
        if 1 + (queries - 1) * probes // (2 * lists) > 1:
            scratch = allocated(9 * pairs + (64 << 10))
            kept, sorting = ids, held + ids + 2 * ids + scratch
        else:
            kept, sorting = 0, held
        selecting = (
            held
            + kept
            + allocated(kernel.tables)
            + (allocated(4 * queries) if kernel.fused else 0)
            + results
            + chosen
        )
        searched = Chunk(queries, kernel.fused, kernel.tables, buffer, chosen)
        return searched, max(sorting, selecting)

    def batches(limit):
        rows, arrays = rows_of(limit)
        free = max(limit - arrays, 0)
        share = min(free * 40 // 100, 1 << 30)
        per_query = 4 * (extended + rotated + probes) + 4 * (lists + probes)
        chunks = []
        peak = 0
        for queries in parts(n, rows):
            outer = max(min(share // per_query, queries), 1)
            fine = chunk_queries(outer, share)
            most = 0
            for batch in parts(queries, outer):
                matching = (
                    allocated(4 * batch * lists)
                    + allocated(4 * batch * probes)
                    + selection(batch, lists, probes)
                )
                most = max(most, matching)
                for q in parts(batch, fine):
                    searched = chunk(q)
                    if searched is None:
                        return None
                    most = max(most, searched[1])
                    if all(seen.queries != q for seen in chunks):
                        chunks.append(searched[0])
            outer_arrays = (
                allocated(4 * outer * extended)
                + allocated(4 * outer * rotated)
                + allocated(4 * outer * probes)
            )
            peak = max(peak, outer_arrays + most)
        return rows, chunks, arrays + peak

    added = round_up(max(pruning_workspace(n, degree) - workspace, 0), ROOM_STEP)
    while True:
        planned = batches(workspace + added)
        if planned is None:
            return None
        rows, chunks, peak = planned
        if peak <= workspace + added:
            return Plan(rows, k, probes, chunks, added, peak)
        added = round_up(peak - workspace, ROOM_STEP)


def searched(name, shape):
    """The search plan of a grid build."""
    n, d, s, g = shape
    metric = "ip" if name.startswith("ip-") else "l2"
    return search_plan(n, d, g // 4, metric, s)


def search_floor(shape, plan):
    """What the search must hold at its most: the IVF-PQ index, its lists
    and the most the plan takes of the workspace."""
    n, d, _, _ = shape
    return index_floor(d) + lists_floor(n, d) + plan.peak


def search_phase(d, plan):
    """The search's fitted terms, by its largest chunk: its queries and
    their lists, and whether its kernel leaves the selection of the
    candidates to a pass of its own, which takes a few MB more than the
    plan counts."""
    largest = max(plan.chunks, key=lambda chunk: chunk.queries)
    return {
        "1": 1.0,
        "d": float(d),
        "queries": float(largest.queries),
        "queries lists": float(largest.queries * plan.probes),
        "rows k": float(plan.rows * plan.candidates),
        "unfused": 0.0 if largest.fused else 1.0,
    }


def search_peak(model, name, shape):
    """The search's device peak: its floor and fitted terms."""
    plan = searched(name, shape)
    return search_floor(shape, plan) + predict(model, search_phase(shape[1], plan))


def other_m_peaks(records):
    """small-m.json's builds, fp32 in L2: each input, its shape with m as the
    service lowers it, and its peak."""
    builds = []
    for r in records:
        n, d = map(int, r["input"].split("-")[1].split("x"))
        builds.append((r["input"], (n, d, 4, 4 * min(r["m"], n // 2 // 4)), r["peak_bytes"]))
    return builds


def small_main(runs_dir, out):
    """The models of a build of at most 50,000 vectors, fitted to the
    grid-small builds less the 35,000-vector ones, and scored on those: its
    seconds, and the device memory its search takes, the IVF-PQ index and
    the most its batches take of the workspace (search_floor, by
    search_plan) plus fitted terms. The build's peak is the larger of that
    and of the two phases of fits.json, the IVF-PQ build's in the workspace
    with the search's room. The memory is fitted to small-m.json's
    builds as well: six of those inputs at m 4 to 128. The seconds are fitted
    to small-m-runs.json's as well: the same six at m 4 to 256, none of them
    of the 35,000 vectors left out."""
    runs = json.loads((runs_dir / "small-runs.json").read_text())
    runs = with_tight_peaks(runs, runs_dir / "small-tight.json")
    other_m_runs = json.loads((runs_dir / "small-m-runs.json").read_text())
    warm_up = "l2-10000x128"

    def split(records):
        builds = [
            r
            for r in records
            if r["task_status"] == "COMPLETED_INDEX_BUILD" and r["input"] != warm_up
        ]
        return (
            [r for r in builds if r["shape"]["doc_count"] != SMALL_HELD_OUT],
            [r for r in builds if r["shape"]["doc_count"] == SMALL_HELD_OUT],
        )

    train, held = split(runs)
    # None of small-m-runs.json's inputs is of 35,000 vectors today, so all
    # its builds are fitted; one that was would be scored, not fitted.
    other_m, other_m_held = split(other_m_runs)
    fits = {
        "failed_builds": [
            {"input": r["input"], "m": r["shape"]["m"], "error": r["error_message"]}
            for r in runs + other_m_runs
            if r["task_status"] != "COMPLETED_INDEX_BUILD"
        ],
        "build_seconds": linear(
            small_terms, OBSERVED["build_seconds"], train + other_m, held + other_m_held
        ),
    }

    device_fits = json.loads((runs_dir / "fits.json").read_text())["device_peak_bytes"]

    def other(name, shape):
        # The IVF-PQ build batches in the workspace with its search's room.
        n, d, s, g = shape
        workspace = WORKSPACE + searched(name, shape).added
        ivf_pq = ivf_floor(n, d, s, g, workspace) + predict(
            device_fits["ivf_pq_phase"], ivf_phase(n, d, s, g, None)
        )
        graph = n * g * 4 + predict(
            device_fits["graph_phase"], {"1": 1.0, "n g": n * g, "min(n, rows) g": n * g}
        )
        return max(ivf_pq, graph, graph_floor(n, d, s, g) + pruning_workspace(n, g))

    def peaks(records):
        return [(r["input"], shape_of(r), r["device"]["peak_bytes"]) for r in records]

    # The builds that peak in the search: those well past both phases.
    # As for the seconds, an input of 35,000 vectors in small-m.json, which
    # has none today, would be held out: scored with the others left out.
    other_m = other_m_peaks(json.loads((runs_dir / "small-m.json").read_text()))
    fitted_m = [build for build in other_m if build[1][0] != SMALL_HELD_OUT]
    held_m = [build for build in other_m if build[1][0] == SMALL_HELD_OUT]
    mine = [build for build in peaks(train) + fitted_m if build[2] > 1.1 * other(*build[:2])]
    plans = [searched(name, shape) for name, shape, _ in mine]
    model = fit(
        [search_phase(shape[1], plan) for (_, shape, _), plan in zip(mine, plans)],
        [peak - search_floor(shape, plan) for (_, shape, peak), plan in zip(mine, plans)],
        [peak for _, _, peak in mine],
    )

    def score(builds):
        predicted = [
            max(other(name, shape), search_peak(model, name, shape)) for name, shape, _ in builds
        ]
        return errors(predicted, [peak for _, _, peak in builds])

    fits["device_peak_bytes"] = {
        "model": "max(fits.json's phases, the IVF-PQ index and lists + the search plan's most"
        " + search phase)",
        "search_phase": model,
        "fitted_to": len(mine),
        "train": score(peaks(train)),
        "held_out": score(peaks(held) + held_m),
        "other_m": score(fitted_m),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "small-fits.json").write_bytes((json.dumps(fits, indent=1) + "\n").encode())
    print(json.dumps(fits, indent=1))


def cpu_fits(cpu):
    """The CPU build's model per thread count, the 500,000-vector builds
    left out."""
    fits = {}
    for threads in sorted({r["threads"] for r in cpu}):
        mine = [r for r in cpu if r["threads"] == threads]
        cpu_train = [r for r in mine if r["shape"]["doc_count"] != CPU_HELD_OUT]
        cpu_held = [r for r in mine if r["shape"]["doc_count"] == CPU_HELD_OUT]

        def rows(records):
            return [cpu_terms(r["shape"]["doc_count"], r["shape"]["dimension"]) for r in records]

        model = fit(rows(cpu_train), [r["seconds"] for r in cpu_train])

        def score(records, model=model):
            return errors(
                [predict(model, row) for row in rows(records)], [r["seconds"] for r in records]
            )

        fits[f"cpu_seconds_{threads}_threads"] = {
            "terms": model,
            "train": score(cpu_train),
            "held_out": score(cpu_held),
        }
    return fits


def with_tight_peaks(runs, path):
    """`runs` with each build's device peak the larger of its sample and
    its reading in `path`, a tight.json, where there is one."""
    if not path.exists():
        return runs
    tight = {(t["input"], t["m"]): t["peak_bytes"] for t in json.loads(path.read_text())}
    for r in runs:
        reading = tight.get((r["input"], r["shape"]["m"]))
        if reading is not None and r.get("device"):
            r["device"]["peak_bytes"] = max(r["device"]["peak_bytes"], reading)
    return runs


def main():
    if sys.argv[1] == "binary":
        binary_main(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
        return
    if sys.argv[1] == "small":
        small_main(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
        return
    runs_dir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    runs = with_tight_peaks(
        json.loads((runs_dir / "runs.json").read_text()), runs_dir / "tight.json"
    )
    # Builds at m 64 to 192, which time the build at wider graphs than the
    # grid's: only the build's seconds are fitted to them.
    wider = json.loads((runs_dir / "m-runs.json").read_text())

    def split(records):
        builds = [
            r
            for r in records
            if r["task_status"] == "COMPLETED_INDEX_BUILD" and r["shape"]["doc_count"] >= 100_000
        ]
        return (
            [r for r in builds if r["shape"]["doc_count"] not in GPU_HELD_OUT],
            [r for r in builds if r["shape"]["doc_count"] in GPU_HELD_OUT],
        )

    train, held = split(runs)
    wider_train, wider_held = split(wider)
    fits = {
        "failed_builds": [
            {"input": r["input"], "m": r["shape"]["m"], "error": r["error_message"]}
            for r in runs + wider
            if r["task_status"] != "COMPLETED_INDEX_BUILD"
        ]
    }
    for target, terms in TERMS.items():
        if target == "build_seconds":
            fits[target] = linear(
                terms, OBSERVED[target], train + wider_train, held + wider_held
            )
        else:
            fits[target] = linear(terms, OBSERVED[target], train, held)
    fits["device_peak_bytes"] = device(train, held)
    cpu_path = runs_dir / "cpu.json"
    if cpu_path.exists():
        fits.update(cpu_fits(json.loads(cpu_path.read_text())))
    out.mkdir(parents=True, exist_ok=True)
    (out / "fits.json").write_bytes((json.dumps(fits, indent=1) + "\n").encode())
    print(json.dumps(fits, indent=1))


if __name__ == "__main__":
    main()
