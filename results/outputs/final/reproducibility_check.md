# Reproducibility check

The synthesis adds no scheduling implementation. The previous sources,
archives, manifests and Phase 6 manuscript are retained. The verifier checks
archived Phase 5–7 artifacts and earlier source hashes against recorded
SHA-256 inventories. It reconstructs the original attention, the original
MLP and the padded attention weights in float32 and float64 and checks their
canonical hashes. A separate SHA-256 check verified all 2,530 original
BenchPilot files against the pre-audit snapshot.

## Tables, figures and draft

From the project root, with the installed review environment:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python outputs/final/regenerate.py
python outputs/final/build_tex.py
cd outputs/final
pdflatex -halt-on-error manuscript.tex
```

The first command recomputes 120 paired ratios and confidence intervals
from the archived case-level CSV, verifies trace totals and memory
summaries, and regenerates three PDF/PNG figures and the audited table.
The table and the three PNGs matched byte for byte across two runs.
PDF files may contain changing timestamps. The LaTeX preview compiled to
five pages. All pages were rendered and inspected. No venue template is
applied.

## Dataset-independent verification

The synthesis takes the archived timing medians as input. It does not
claim to reproduce fresh timer samples byte for byte. The original timing
harness uses synthetic generation, requires no raw BenchPilot inputs and
records new timings if invoked. Run it from a disposable workspace that
has the source tree and the original Phase 7 protocol JSON if preserving
the original Phase 8 outputs.

A clean temporary directory containing only the source tree and Phase 8
scenario manifest reproduced 48 policy/precision trace runs and 628
scheduling decisions across all sizes and both categories, with no
BenchPilot data present. The earlier complete data-free Phase 5 replay
is available in the Phase 6 reproduction package. This synthesis did not
rerun the full Phase 8 timing experiment.

All 35 workspace regression tests passed, including the float16 near-tie,
dummy-host exclusion, and unweighted rejection channel tests.

[Regeneration log](regeneration.log) · [Clean trace smoke](clean_synthetic_smoke.log) · [Regression log](tests.log) · [Phase 8 protocol](../phase8/protocol.md) · [Full Phase 5 replay](../phase6/reproducibility/full_run.log)
