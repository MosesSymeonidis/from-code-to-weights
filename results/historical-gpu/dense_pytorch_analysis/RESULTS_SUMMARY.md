# Dense interference and frozen-circuit overhead in Algorithm C

## Results

Dense interference primarily increased transfer time and device memory. Across the 22 comparable cells, the dense-to-compact prepared-forward ratio ranged from 0.90 to 1.01, with a median of 0.98 across cells. The pointwise interval included 1 in 13 cells and fell below 1 in nine. End-to-end ratios ranged from 0.98 to 10.65, with 18 of 22 intervals above 1. Dense prepared storage ranged from 11.0× to 203× compact storage.

Under the shared dense representation, S2 and S3 took longer to execute on prepared inputs in all 22 cells. Relative to the dense conventional baseline, S2 prepared-forward ratios ranged from 1.17 to 1.58 and S3 ratios ranged from 1.18 to 1.49. All 44 pointwise intervals lay above 1. Median ratios across cells were 1.21 for S2 and 1.22 for S3. Packing and upload were similar among the dense engines, with median cross-cell ratios of about 1.02 for both circuits relative to direct dense.

At 256×256 and batch 32, the largest admitted dense cell, conventional dense PyTorch spent 879.5 ms packing and uploading out of 949.6 ms end to end. Compact PyTorch took 89.2 ms end to end. The dense-to-compact ratio was 10.65 with a 95% interval of [10.23, 11.08]. The prepared-forward medians were 61.2 ms for compact, 60.0 ms for dense, 78.8 ms for S2 and 78.6 ms for S3. Relative to dense, the prepared-forward ratios were 1.31 [1.29, 1.55] for S2 and 1.31 [1.30, 1.47] for S3. End-to-end medians for S2 and S3 were 974.5 ms and 971.3 ms. Dense throughput was 33.7 scheduling instances/s versus 358.9 for compact.

In that cell, dense PyTorch used 4.00 GiB of input storage and a 4.02 GiB median GPU allocation peak. Compact used 20.2 MiB of input storage and peaked at 36.2 MiB. Both frozen circuits peaked at 4.04 GiB. The dense engine's median readout was 9.57 ms. Its synchronized first tick during performance setup was 2.13 s, including a median 2.00 s in the Inductor backend.

## Experimental design

We extended the completed Azure Packing Trace nc16 evaluation with a conventional dense-input PyTorch baseline. The new engine uses the direct greedy placement update and an Inductor-compiled FP32 directional-cost gather. It consumes the same contiguous host-major, two-direction input used by the frozen S2 and S3 circuits. The design covers eight workload-by-host dimensions, three batch sizes, five cohorts, five recorded rounds and three warm-ups. The exact archived Azure payload, scenario-generation code, workload ordering, cohort assignments, seeds and oracle state digests define the comparison.

This baseline supports two comparisons. Dense versus compact direct PyTorch measures the change from compact factor arithmetic to dense input, including the resulting difference in CPU-to-GPU transfer and device memory access. S2 and S3 versus dense direct PyTorch compare the implementations under the same directional-cost representation. Their prepared-forward differences include the circuit arithmetic, auxiliary inputs, state representation and compiler lowering. Interpret these contrasts as specific to these implementations and this workload design.

## Timing and uncertainty

The original timing region starts after host-side directional cost expansion. End-to-end timing includes packing, upload, the recurrent loop and readout. Prepared-input timing starts with resident inputs. Prepared-forward time ends at device synchronization before readout. Compiler timings are captured separately. Peak memory is the PyTorch allocated high-water mark, and input bytes count unique tensor storage. Throughput divides batch size by end-to-end time.

We report per-cell medians and pointwise 95% hierarchical bootstrap intervals with 10,000 resamples. For cross-session ratios, the resampler selects common scenario cohorts across sessions and selects rounds independently within each session and cohort. The reported ratios divide the numerator median by the denominator median. The intervals reflect sampling within the two execution sessions. The original randomized paired design applies to the archived engines alone. Cross-session environmental changes remain a separate source of uncertainty.

The archived measurements were collected on December 1, 2026, and the extension was collected on December 2, 2026. Clock rates, thermals, host scheduling, cache state and external GPU activity between telemetry samples may differ even when hardware and software fields agree. A fresh Inductor cache was used for the extension, so first-tick and backend compilation measurements describe the observed cache histories.

## Correctness and coverage

The full sweep produced 550 timing observations across 22 dense cells. 
All 110 admitted CUDA cohorts matched the archived reference for all 5,160 lane trajectories, comprising 437,400 decoded states including the absorbing tick. The assignment, residual capacity, pointer and terminal status were included in each comparison. The ten remaining cohorts belong to 256×128 and 256×256 at batch 128. The directional tensors alone require 8 and 16 GiB, respectively, and the original 8 GiB device guard rejected both cells before allocation. The historical dense S2 and S3 configurations had the same exclusions. The compact baseline qualified in all 24 design cells.


The recorded nc16 CPU, Tesla T4, GPU memory capacity, NVIDIA driver, CUDA, Torch, Python, compiler and OS fields matched the archive. The staged Python dependency lock matched exactly. The resident external GPU context held 2,872 MiB in the extension and 2,822 MiB in the archived telemetry. Both extension timing phases passed 30 one-second quiet samples. The resident context reported no SM or memory activity in 955 sampled rows. Subsecond contention and session-to-session variation remain possible.
