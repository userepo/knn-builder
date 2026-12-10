# CAGRA build parameters

The parameters the upstream remote-vector-index-builder builds a float, fp16 or byte CAGRA graph with, as `knn-gpu` must reproduce them, and where each comes from. Sources are pinned:

- **rvib**: [remote-vector-index-builder](https://github.com/opensearch-project/remote-vector-index-builder) at `59c796a`, paths under `remote_vector_index_builder/core/`. Its service differs from `ea7db9f`'s, which `fixtures/` and most of `tools/` are pinned to, only in the `n_probes` of segments of at most 50,000 vectors, and through it in their effective m. `tools/oracle/build_tables.py`, which writes `knn-gpu`'s test data from the service's code, runs on `59c796a`.
- **Faiss**: Faiss `0ca9df4` with the three patches in rvib's `base_image/patches` applied; paths under `faiss/gpu/`.

Any difference shows up as recall drift, measured against the spread of the service's own builds in `fixtures/ea7db9f/service-20000x128.json`; the comparisons below were made against its builds at 3a02e64, `fixtures/parity/service-20000x128.json`, which are the same spread (`fixtures/README.md`). All of these builds probed 5 lists; at `59c796a` the same 20,000-vector inputs probe all 141, and the two services have not been compared on them since.

## Per request

Computed from the request's `doc_count`, `dimension` and `m` (`index_builder/faiss/faiss_index_build_service.py`, `build_index`).

| Parameter | Rule | Source |
| --- | --- | --- |
| `n_lists` | `int(math.sqrt(doc_count))`: a correctly rounded double square root, truncated | `index_builder/index_builder_utils.py:49`, used at `faiss_index_build_service.py:105` |
| IVF-PQ search `n_probes` | up to 50,000 vectors (`EXHAUSTIVE_PROBE_MAX_DOCS`) every list, `max(n_lists, 1)`; past that 5 (Faiss's default is 20) | `index_builder_utils.py:23, 52-74`, used at `faiss_index_build_service.py:106-110, 120`; the 5, `common/models/index_builder/faiss/ivf_pq_search_cagra_config.py:18` |
| effective m | `n_lists' = max(n_lists, 1)`; `candidates = min(n_probes, n_lists') * doc_count // n_lists'`; `max_degree = min(candidates // 2, doc_count - 1)`; `m = max(1, min(m, max_degree // 4))`, with the `n_probes` above | `index_builder_utils.py:77-101`, used at `faiss_index_build_service.py:111` |
| `graph_degree` | effective m x 4 (`GRAPH_DEGREE_PER_M`) | `index_builder_utils.py:18`, `faiss_index_build_service.py:121` |
| `intermediate_graph_degree` | effective m x 4, equal to `graph_degree` | `faiss_index_build_service.py:122` |
| `pq_dim` | `int(dimension / 4)` (`PQ_DIM_COMPRESSION_FACTOR`); 0 below 4 dimensions, which leaves the choice to cuVS | `faiss_index_build_service.py:51, 115-118` |
| metric | `l2` gives cuVS `L2Expanded`, `innerproduct` gives `InnerProduct` | `index_builder_utils.py:114-118`; Faiss `utils/CuvsUtils.h:36-43` (`metricFaissToCuvs(metric, false)`) |
| numeric type | `float` builds over float32, `half_float` over float16 (an fp32 blob is converted to fp16 on download), `byte` over int8, with every other parameter as for float | `common/models/index_builder/faiss/faiss_gpu_index_cagra_builder.py:179-186` |
| `efConstruction`, `efSearch` | the request's `ef_construction` and `ef_search` (defaults 100 and 100), written into the file, not used by the build | `common/models/index_builder/faiss/faiss_index_hnsw_cagra_builder.py:33-37, 121-122` |

Example: 100 vectors with m = 16 give `n_lists` 10, all 10 probed, so 100 candidates, a maximum degree of 50 and an effective m of 12, so degree 48; the service logs "Using m=12 instead of m=16". 150 vectors keep m = 16 (degree 64).

With every list probed, a vector sees all the others however unevenly they fall into the lists, and m is lowered only where 4m is more than half the vectors. Up to `ea7db9f` the service probed 5 lists at every size. Some vectors of a small segment could then see fewer candidates than the degree, and cuVS refused the graph ("too many invalid or duplicated neighbor nodes"); 150 vectors got m 7. `fixtures/README.md` ("At 59c796a") has what the change costs in time and device memory.

Binary vectors take another path, below.

## Binary vectors

A `binary` request builds through Faiss's `GpuIndexBinaryCagra` (rvib `faiss_gpu_index_cagra_builder.py:189-207`) and its `BinaryCuvsCagra` (Faiss `impl/BinaryCuvsCagra.cu`, with rvib's patch 0003): an NN-descent graph in Hamming distance over the packed bits, d / 8 bytes a vector. None of the IVF-PQ settings above apply, and neither does the refinement rate.

| Parameter | Value | Source |
| --- | --- | --- |
| `graph_degree`, `intermediate_graph_degree` | the requested m x 4, both: no effective m | rvib `faiss_index_build_service.py:124-130` |
| graph build algorithm | NN-descent, `nn_descent_params(intermediate_graph_degree)` | Faiss `BinaryCuvsCagra.cu:154-161` |
| NN-descent `max_iterations` | 20, Faiss's `nn_descent_niter` default, which rvib leaves | Faiss `GpuIndexCagra.h:184` |
| metric | `BitwiseHamming`, for the CAGRA build and for NN-descent; the request's `space_type` is not read | Faiss `BinaryCuvsCagra.cu:65, 160` |
| `attach_dataset_on_build` | cuVS's default: patch 0003 drops Faiss's assignment | rvib `base_image/patches/0003` |
| dataset | the host bits copied to a padded device dataset, built on through its view; patch 0003 builds float, fp16 and byte vectors from host memory, but not binary ones | Faiss `BinaryCuvsCagra.cu:180-188` with patch 0003 |

Every other `cagra::index_params` field keeps libcuvs 26.08.01's default. cuVS lowers both degrees where the vectors are too few, to their count less one: at m 16, a build of 40 vectors has degree 39, logged as warnings. `knn-gpu` builds through the shim's `knn_cagra_build_binary`, which reports the degree cuVS built.

## The projection

With `project_link_to_base_layer` true, a float, fp16 or byte graph is changed after the build and before the write, as rvib changes it once the GPU index is copied to the CPU (`common/models/index_builder/faiss/faiss_index_hnsw_cagra_builder.py:145`, `index_builder/faiss/cagra_upper_level_projection.py:128-181`): when the gate finds less than 99% of the nodes reachable, the nodes an HNSW of the graph's m would put on level 1 get an HNSW level of their own, whose links are written into their rows. A binary request's field is ignored, as rvib ignores it. `knn-write`'s `projection` module ports rvib's, and its tests hold each step to rvib's on the same inputs.

| Parameter | Value | Source |
| --- | --- | --- |
| layer 1's M, and its share of the nodes, 1 / M | the effective m above, a quarter of the graph's degree | rvib `faiss_index_build_service.py:111, 166` |
| layer 1's efConstruction | the request's `ef_construction`, which `upper_level_ef_construction` 0 leaves | `faiss_index_hnsw_cagra_builder.py:63, 105` |
| metric | the index's: L2, or inner product for `innerproduct` | `cagra_upper_level_projection.py:163` |
| vectors | float32 copies of the promoted rows of the downloaded vectors (fp16 for `half_float`, int8 for `byte`) | `cagra_upper_level_projection.py:162` |
| gate | the largest share a breadth-first search reaches from 3 nodes `numpy.random.default_rng(12345)` draws; at 0.99 or more (`upper_level_skip_if_reachable`) the graph stays as built | `cagra_upper_level_projection.py:189-210`; `faiss_index_hnsw_cagra_builder.py:73` |
| `upper_level_max_share` | 0.5: a full row gives up at most half its slots, its last | `faiss_index_hnsw_cagra_builder.py:66` |
| `upper_level_protect_last_in_edge` | true | `faiss_index_hnsw_cagra_builder.py:69` |
| threads | a quarter of the processors, at least one, as rvib sets Faiss's OpenMP threads; but rvib counts the machine's (`os.cpu_count()`) and knn-builder those the process may use (`available_parallelism`, which honors its CPU affinity and cgroup quota), so in a container limited to fewer processors it takes fewer | rvib `index_builder/index_builder_utils.py:26-34`, `faiss_index_build_service.py:100` |

Layer 1 is where the two part, when it holds more than 100 nodes. Faiss then inserts its nodes on its OpenMP threads, each seeing only part of the others' work, so on a machine of 8 processors or more, where rvib gives Faiss two threads or more, rvib's layer differs from run to run. `knn-write` inserts them in deterministic batches instead, each batch's nodes searching the layer as the batches before left it, then linking in order: one layer whatever the thread count, held to Faiss's own one-thread layer in its link count, link length and reach (`crates/knn-write/tests/projection.rs`). A layer of 100 nodes or fewer Faiss inserts on one thread whatever its thread count (`IndexHNSW.cpp:151`; three such layers come out of it on 8 threads as on one, in `crates/knn-write/tests/data/projection.json`), and so does `knn-write`, one node at a time in Faiss's order: that layer equals rvib's entry for entry. On a machine of fewer than 8 processors rvib's larger layers are one-thread layers too, the same every run, where `knn-write`'s stay the batched ones, the same on every machine. A failure leaves the graph as built, with a warning, as rvib's does (`cagra_upper_level_projection.py:121-125`).

Both services' projections are measured over clustered inputs in `fixtures/ea7db9f/projection/`, five builds of each (the README's benchmark has the table). The gate, the draw and the link step come out as rvib's: both leave the connected control as built, both promote the same 18,831 of 300,000 nodes at m 16, and every graph that was a component a cluster becomes one component. With `knn-write`'s layer 1 the projection adds 0.2 to 0.7% more links than with Faiss's, built on eight threads, and the recall follows rvib's: at 100 within 0.0003 on every graph projected, and at 10 a mean within 1.7 standard deviations of rvib's five builds on every input, 0.005 above it at the most. The batches cost time at this size. Layer 1 over those 18,831 nodes takes 0.21 to 0.27 s on eight threads where Faiss takes 0.13 to 0.18 s: it goes in as 235 batches, whose threads, kept from one batch to the next, are woken to search and again to link back, each batch waiting for its slowest search before it links, where Faiss's threads insert without a pause, a lock a node. The gate is the faster, 0.05 s against 0.26 s on the control, and the link step takes 0.05 to 0.06 s against 0.07 to 0.08 s.

## Fixed

Set by rvib on every build; where rvib leaves a Faiss field alone, Faiss's default is listed, since it differs from cuVS's in places.

| Parameter | Value | Set by |
| --- | --- | --- |
| graph build algorithm | IVF-PQ | rvib `faiss_gpu_index_cagra_builder.py:40, 124-132` |
| `kmeans_n_iters` | 20 | rvib `faiss/ivf_pq_build_cagra_config.py:23` |
| `kmeans_trainset_fraction` | 0.1 (Faiss's default is 0.5) | rvib `ivf_pq_build_cagra_config.py:25` |
| `pq_bits` | 8 | rvib `ivf_pq_build_cagra_config.py:31` |
| `codebook_kind` | `PER_SUBSPACE` (Faiss default) | Faiss `GpuIndexCagra.h:95` |
| `force_random_rotation` | true (Faiss's default is false) | rvib `ivf_pq_build_cagra_config.py:56` |
| `conservative_memory_allocation` | true (Faiss's default is false) | rvib `ivf_pq_build_cagra_config.py:54` |
| IVF-PQ search `lut_dtype` | `CUDA_R_32F` (Faiss default) | Faiss `GpuIndexCagra.h:142` |
| IVF-PQ search `preferred_shmem_carveout` | 1.0 (Faiss default) | Faiss `GpuIndexCagra.h:169` |
| IVF-PQ search `max_internal_batch_size` | 4096 (Faiss default) | Faiss `GpuIndexCagra.h:173` |
| `refinement_rate` | 1.0 (Faiss's default is 2.0) | rvib `faiss_gpu_index_cagra_builder.py:44` |
| `guarantee_connectivity` | false (Faiss default) | Faiss `GpuIndexCagra.h:192` |
| `store_dataset` | false; Faiss builds the graph from the host vectors themselves, through a host dataset view with `attach_dataset_on_build` false, without copying them to the device, and the device index then views the finished graph | rvib `faiss_gpu_index_cagra_builder.py:42`; Faiss `impl/CuvsCagra.cu:228-249` |
| GPU temporary memory | none reserved (`StandardGpuResources.noTempMemory()`) | rvib `faiss_gpu_index_cagra_builder.py:255` |

The intermediate degree is not widened. Unpatched Faiss raises `intermediate_graph_degree` to 1.5 x `graph_degree` when the two are equal; rvib's patch 0002 removes that, so cuVS receives them equal. Calling cuVS directly, as `knn-gpu` does, never widens.

Faiss copies each field above into a default-constructed `cuvs::neighbors::ivf_pq::index_params` and `search_params` (`GpuIndexCagra.cu:63-92`) and into `cagra::index_params` (`impl/CuvsCagra.cu:79-87, 187-195`); every other cuVS field keeps the C++ default of libcuvs 26.08.01. Fields Faiss does not pass include the IVF-PQ search's `internal_distance_dtype` (its own config has one, `GpuIndexCagra.h:151`, but `train_ex` drops it) and `coarse_search_dtype`, so cuVS's defaults apply, `CUDA_R_32F` for both.

## Through cuVS's C++ API

`knn-gpu` reaches cuVS through a C++ shim over the C++ API Faiss uses (`crates/knn-gpu/cpp/knn_cagra.cpp`) and builds the parameters as Faiss does: default-constructed `ivf_pq::index_params`, `ivf_pq::search_params` and `cagra::index_params`, then every field Faiss sets, to the values above. Its dataset path is the service's since ea7db9f: `cagra::build` on a host view of the vectors (`make_host_standard_dataset_view`) with `attach_dataset_on_build` false, so the dataset is never on the device whole, then the graph read from the index (`impl/CuvsCagra.cu:228-249`, where Faiss gives a device index a view of that graph to copy from). Binary vectors are copied to a padded device dataset first, as `BinaryCuvsCagra::train` copies them (`impl/BinaryCuvsCagra.cu:180-188`). Before ea7db9f both took the copying path for every type, and the graphs come out alike either way as far as recall shows (`fixtures/README.md`). Its raft handle is a default-constructed `raft::resources`, as cuVS's C API creates one, where Faiss's comes from `StandardGpuResources`. The shim compiles only against libcuvs 26.08.01 (`cuvs/version_config.h`); another version means checking this page again.

cuVS's C API, which `knn-gpu` called first, cannot pass two of the settings. Its CAGRA build starts from `graph_build_params::ivf_pq_params(extents, metric)` (`cpp/include/cuvs/neighbors/ivf_pq.hpp:3384`) and copies only `n_probes`, `lut_dtype`, `internal_distance_dtype` and `preferred_shmem_carveout` from the C struct (`c/src/neighbors/cagra.cpp:641-647`); the other two keep that constructor's values (`ivf_pq.hpp:3443-3444`). Paths are in cuVS's source at tag v26.08.01 (commit 25b1be4, the commit libcuvs 26.08.01's conda build names).

| Setting | Faiss, so the service and `knn-gpu` | cuVS's C API |
| --- | --- | --- |
| `coarse_search_dtype` | `CUDA_R_32F` (C++ default) | `CUDA_R_16F` |
| `max_internal_batch_size` | 4096 | 131072 |

The first computes the distances to the coarse cluster centers in half precision, which can change which lists a borderline vector probes; the second sets how many queries the search takes at a time. Together they showed in recall, over 20 builds of each 20,000 x 128 input per side, 5 lists probed (`fixtures/parity/`); the shim changed both at once, so how much each one contributes is not measured. Through the C API, recall fell on levels offset from the service's, and 9 of 20 L2 builds fell outside the service's range, where the service's own second ten builds have none outside its first ten. Through the shim, recall falls on the service's levels, and the means are within 0.001 of the service's:

| Input | Service at 3a02e64: mean [range] | Through the C API | Through the shim |
| --- | --- | --- | --- |
| `l2-20000x128` | 0.7695 [0.758, 0.778] | 0.7679 [0.757, 0.780], 9 outside | 0.7701 [0.759, 0.779], 1 outside |
| `ip-20000x128` | 0.7734 [0.758, 0.796] | 0.7701 [0.759, 0.795], none outside | 0.7728 [0.760, 0.796], none outside |
