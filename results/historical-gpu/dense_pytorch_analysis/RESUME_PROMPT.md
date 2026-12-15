# Resume the dense PyTorch Azure extension

Read this directory's four tracking files. Work only in this directory and the separate remote directory `~/benchpilot-dense-pytorch`. Follow the archived five-cohort design. Verify the CPU trajectories, then pilot on nc16 before expanding. Do not execute historical engines for timing.
The archived index, cached input and five CPU Inductor gates are local. The next step is the CUDA pilot using `bash nc16-run.sh pilot`, followed by `python3 verify_pilot.py cuda-results`. The two 256-workload/batch-128 cells are expected to hit the device guard.

## CUDA execution

The staged nc16 directory contains the separate package, archived Azure input and reference index. If the run is active, check `tmux has-session -t dense-pytorch`, `sweep.log`, `sweep.exit` and stage-specific `logs/*.latest`, then mirror `cuda-results/` and `logs/` into this directory. Keep an SSH login open during execution because the host may reclaim tmpfs after logout. If recovery is needed, run `bash nc16-setup.sh` within the same login and confirm the exact dependency lock. Use `bash nc16-run.sh pilot` and `python3 verify_pilot.py cuda-results` before `bash nc16-run.sh sweep`. Completed configuration hashes and checkpoints are reused when the code and environment match.

The command `python3 compare.py archived-results cuda-results aggregated` compares the completed extension with the untouched historical cohort records copied here for packaging. Cross-session ratios use matched cohorts and independently resampled rounds. The published nc16 evaluation was separately audited before the extension.
The CUDA job is in tmux session `dense-pytorch`. It validates the pilot after timing and starts the sweep automatically on success. Its final status is `sweep.exit`.
The CUDA pilot passed all five gates and 25 observations. The main correctness sweep is running. Existing pilot files must be reused. Monitor `logs/sweep-correctness.latest` and `logs/sweep-performance.latest`.
The pilot analysis smoke passed and is documented in PROGRESS.md. Use `python3 audit_telemetry.py . > aggregated/telemetry.json` after the final mirror. Compile the LaTeX fragments with `bash verify_tables.sh aggregated`. Export with `python3 export_zip.py` and independently regenerate the outputs with `bash verify_export.sh <path-to-zip>`.
The CUDA gates through 64 workloads are complete with 60 passes. The 128-workload correctness tier is running. The only timing files currently expected are the completed pilot observations.
The CUDA gates through 128 workloads are complete with 90 passes. Check the 256-workload gates next. Do not start a parallel timing run.
The full correctness sweep is complete with 110 passing and ten explicitly guarded cohorts. The main timing sweep is active. Expect 550 dense timing observations in total, including the 25 from the pilot.
The timing sweep has saved all 300 observations through 64 workloads. Continue mirroring the 128- and 256-workload timings.
The timing sweep has saved all 450 observations through 128 workloads. Finish both 256-workload shapes, then audit coverage and telemetry before publication.
The nc16 sweep exited 0 and the mirror contains all 550 observations. No additional GPU run is needed. Finish aggregate validation, scientific summary and export.

## Completion

The main sweep exited successfully. All 550 timings and 120 gate outcomes are mirrored. The final analysis, 12 PDF figures, six LaTeX fragments and manuscript summary are in this directory. The distributable ZIP is one directory above. Repeat verification with `bash dense_pytorch_analysis/verify_export.sh dense_pytorch_analysis.zip` from the workspace root.
