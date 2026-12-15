# Current state

The exploratory A, B and C architectures, coefficient banks and tensor backend are sealed in `pilot_evaluation/design.sha256`. All 87 exploratory cases passed on CPU and the nc16 Tesla T4, for 1,859 exact state comparisons on each device. The dedicated panel contains 72 inputs. Fifteen historical synthetic and Azure scenarios passed the benchmark and baseline gates. Raw results, CPU RSS, timing and memory summaries, figure and reproduction notes are in `pilot_evaluation/`.

A improved end-to-end latency over frozen A, B reduced T4 allocation with roughly flat latency, and structured C reduced T4 allocation substantially at the largest Azure case. Direct PyTorch and optimized C were faster than the exploratory designs. The ordinary-cost C fallback can use more packed storage than frozen C. See `pilot_evaluation/REPORT.md`.

All 15 formal packets remain prepared and undispatched. The local executable candidate runner passed a confinement canary, and the common interface and development inputs are exported. Live Codex construction isolation and matched-budget enforcement remain unresolved. Filesystem confinement for the runner does not apply to the model context. No formal independent holdout exists yet. The broader synthetic, Azure and historical sweeps and final study outputs remain pending formal candidate freeze and correctness qualification.

## Recurrent compilation and batching

The compiled exploratory stage is complete. The sealed graphs and banks are unchanged. The T4, CPU eager and conservative CPU Inductor fresh qualification paths each passed 64 scenarios and 544 states. The bounded T4 panel covers dimensions 32, 64, 128 and 256 and batches 1, 8, 32, 128 and 512. The tested CPU fallback uses limited fusion. A distinct T4 integer-commit retry passed all 11 previously failed circuit cells. Default failures, original sparse C failures and guard exclusions remain in the ledger.

The compiled results are in `compiled_evaluation/REPORT.md` and the self-contained `../representation_aware_synthesis_compiled_batched.zip`. All timing jobs have finished. The 15 formal construction trials remain undispatched. The separate neural-tournament analysis is symbolic.

## Final experimental execution

The current user-authorized evaluation uses the sealed exploratory designs and the integer-commit backend. Formal construction remains deferred. CPU and nc16 T4 passed 12 fresh compiled configurations each (164 scenarios per device). The archived CPU correctness replay passed all 1,084 cases and 20,540 state checks. Earlier compiler failures and the initial verifier attempt remain in the evidence.

The CPU supervisor holds `final_evaluation/cpu/run.lock`. The nc16 queue is running under PID 2123981 with Torch 2.5.1+cu124 and NumPy 1.26.4 in the study-local runtime. It reuses the SHA-256 verified bounded Azure fixture already on nc16. See `final_evaluation/coverage.json` for the latest local audit. GPU counts lag until the remote evidence is mirrored. The export is pending complete collection and archive verification.

Both hosts have serial supplemental queues waiting on the primary locks. The CPU queue will first repair the pre-revision-2 diagnostic cells, then execute 240 hash-matched Phase 10B cases and 164 supplemental cells. The T4 supplemental queue, PID 2139797, runs the same 164 supplemental cells using Phase 11, Phase 12A confirmation, and weighted historical panels. Refer to `continue_final_panel.sh`, `final_evaluation/cpu-supplement-supervisor.log`, and the remote `final_evaluation/cuda-supplement-supervisor.log`. Use `package_final.py` after verification.

At the 22:48 EET checkpoint the audit had 164 CPU and 106 nc16 primary revision-2 configurations, 12,263 total distinct timing rows including diagnostic attempts, and no timing gaps among worker-completed method gates. The 1,190 pending items include both queued historical supplements. The active queues continue beyond these snapshot counts.

The local evidence watcher uses `watch_final_panel.py`. It refreshes coverage from the launch evidence, mirrors closed nc16 runs at progress milestones, and invokes `package_final.py` after both queues finish and coverage has no pending tasks or repetition gaps. Its log is `final_evaluation/watch-supervisor.jsonl`. Aggregate GPU telemetry is recorded by nc16 PID 2157752 in `final_evaluation/t4-gpu-telemetry.csv`.

At 23:08 EET the race-safe watcher was active as PID 156582 in `final_evaluation/watch-supervisor-r3.jsonl`. A local audit matched all completed methods to exact gates and had no repetition gaps. It covered 179 CPU and 141 T4 experimental configurations, with 14,108 distinct raw timing rows including diagnostic and in-progress records. The remaining 1,260 configurations are awaiting their workers. Use the latest coverage audit on recovery.

2026-12-03 07:53 EET. Verified 470/910 CPU and 670/670 T4 configurations and 45,250 deduplicated timing rows, including 210 CPU diagnostics. CPU primary and the three diagnostic repairs ended. Phase 10B is active under supervisor PID 84, with 24/240 covered and 224 CPU supplements queued. On nc16 both panels ended, with no remaining benchmark workers. Its full snapshot is `final_evaluation/nc16-watch.965lahaj/`. Watcher PID 156582 holds its lock and is polling in `final_evaluation/watch-supervisor-r3.jsonl`. No runs were restarted. No timing gaps were found among admitted methods in completed runs. Memory admission excluded 720 CPU and 809 GPU method entries. Each device had 60 processed configurations with no admitted methods. Previous T4 startup failures are retained and their configurations were recovered. There are no currently identified blocked configurations. Final ZIP is pending CPU completion and the archive gate.
