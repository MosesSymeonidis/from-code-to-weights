# Progress

- Read the original trace-driven progress, decisions, manifest and resume instructions. Audited the original nc16 Azure matrix and located its cached Azure input and archived trajectory hashes. SSH reached nc16. The historical temporary runtime has been reclaimed.
- Indexed all 120 archived Algorithm C cohorts and recovered the original cached Azure payload. The dense-only regression test and all five CPU Inductor gates at 16×16/batch 1 passed.
- Restored and verified the archived package lock on the original nc16/Tesla T4 in separate tmpfs. The five CUDA correctness workers finished and the timing pilot reached its original 30-second quiet check.
- CUDA pilot passed all five archived gates and produced 25 observations on nc16. The pilot verification released the full correctness sweep. A local mirror is collecting checkpoints and telemetry.
- Pilot analysis reproduced all four implementations' 16×16/batch-1 summaries. The pilot median end-to-end latency was 4.435 ms for dense and 4.453 ms for archived compact. The pilot quiet check recorded 30 zero-utilization samples and the resident context showed no reported activity in 34 samples. The separate analysis copy now handles dense-only results.
- All 60 CUDA cohort gates through 64 workloads passed. The 128-workload gates are in progress. The recorded pilot hardware and software fields exactly matched the archived nc16 configuration.
- All 90 CUDA cohort gates through 128 workloads passed. The largest admitted input through that tier was 2,152,072,832 bytes. The 256-workload tier is running.
- CUDA correctness completed 120 cohorts. All 110 admitted cohorts passed, covering 5,160 lane trajectories and 437,400 decoded tick states. The device guard excluded ten cohorts at 256×128/batch 128 and 256×256/batch 128. Main timing is running.
- Timing is complete through 64 workloads with 300 dense observations and no reported timing failures. Timing is in progress at 128 workloads.
- Timing is complete through 128 workloads with 450 dense observations and no reported timing failures. The remaining timings cover batch 1 and batch 32 at both 256-workload shapes.
- The nc16 sweep exited 0 after writing all 550 expected dense timings, with all phase markers present and zero timing failures. The full mirror is local and final aggregation is running.
- Final analysis confirmed 22 qualified dense cells and matched all 120 cohort configurations to the archive. The independent review matched 2,780 historical records byte for byte to the published ZIP. Rendered and inspected 12 grayscale figures. All six LaTeX fragments compiled within a 3.5-inch column. The package is ready for export and replay verification.
- Export verification passed after independent extraction. The regenerated numerical CSVs, metadata, telemetry summary and six LaTeX fragments matched byte for byte. Released the nc16 runtime login after the successful mirror.
