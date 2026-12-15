# Execution and scaling methods

## Frozen circuit translation

The exporter reads the original forward methods and coefficient sources. It replaces NumPy operations with PyTorch operations and emits tensor-only state returns. The hard-attention read uses the original affine projections, score matrix, first-maximum selection and value gather. The worker runs the existing MLP's affine and ReLU operations over its full padded dimensions. The synthesized worker uses an external workload clock, as in Phase 10, with static address rows and batched tensor index selection. It keeps the selected host inside the network. The pruned conflict checkpoint uploads its conflict matrix, host prior and address table, with the original 18 coefficients.

The model matrix covers manual attention, manual MLP and the first preselected Phase 10B checkpoint for each S1, S2 and S3 strategy-policy cell. It also contains the Phase 10 originals, the pruned conflict model, and the archived repair for the weighted original. The weighted S3 entry uses the masked-rank topology. The weights and their recorded source hashes are in the exported checkpoint inventory. A strategy label identifies how the checkpoint was found. Runtime differences come from the selected topology and tensor realization.

## Correctness and timing

Every measured configuration replays the native trace, including one extra terminal tick. The gate compares host assignment, pointer, terminal status and each resource balance after every tick. GPU lanes hold separate fixtures, orders and state. The state is carried inside CUDA across ticks. Batch counts 4 and 8 are compared with sequential runs of those same cases, grouped by the complete set of fixture IDs. No CPU worker pool or parallel C path is used.

The neural loop executes a fixed number of ticks equal to the number of workloads. The conventional schedulers can stop updating once they reach a terminal state. The compiled mode optimizes one fixed-shape batched recurrent step at a time. A Python loop submits those steps in order. Compile startup is recorded separately from warmed runs. Standard single and batch runs use three warmups and 20 repetitions. Shape/model blocks are randomly ordered from a recorded seed. The repetitions describe within-session timing variation on a shared host.

Inputs are pre-encoded on the host and weights are already loaded. The end-to-end GPU timer covers packing and host-to-device upload, the synchronized recurrence, device-to-host readout and final decoding. The resident timer starts with inputs already on device. CUDA stream-event duration includes device kernels and any intervening launch gaps. The profiler can identify the fraction of that span in kernels. Reported peak memory is PyTorch peak allocated device memory for the warmed benchmark block, including resident buffers and an end-to-end observation. GPU memory held by other users and CUDA library memory beyond the PyTorch allocator are outside that measure. NVML records device-wide memory and utilization separately.

The conventional runs report both timings from raw scenario records and timings with the reference problem or static C input arrays prepared. Prepared C still resets mutable arrays and decodes the transition results. This distinction matters for weighted workloads because packing the directed terms has a substantial cost. The main speedup comparison uses prepared sequential C and Python. A second set of warmup and profile observations supports diagnosis, with performance comparisons drawn from the full repeat runs.

## Dominant scaling terms

Let N be workload count, M host count, B batch size and P the fixed padding limit of 32.

| Circuit | Dominant per-tick work per instance | Main memory terms |
| --- | --- | --- |
| Manual attention | The peer score matrix uses order N³ entries from N² edge queries and N workload keys. Host blocking and weighted aggregation add order MN² work. | N³ transient peer scores and MN² weighted edge terms |
| Manual MLP | Weighted gates and reductions use order P³ work. Unweighted masks and the host winner use order P². | P³ weighted cost and mask buffers, P² unweighted |
| Full synthesized | Resident graph and weighted gates use order NM work. Pairwise or prefix rival comparisons use order M². | MN² directional inputs, NM assignment and M² prior |
| Pruned conflict | Conflict gating and prefix selection use order NM + M² work, with fewer kernels and no directional inputs. | N² graph and addresses, NM assignment and M² prior |

Batching multiplies per-instance state and work by B and shares checkpoint coefficients. A full scheduling run may submit N recurrent ticks. Larger synthetic inputs use dynamic synthesized layouts because the original manual encoders are bounded at 32. The synthetic weighted pair-rank circuits also have coefficient-dependent legality guards, which require an explicit worst-case witness beyond ordinary random scaling traces.
