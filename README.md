# From Code to Weights

**LLM-Assisted Synthesis of Programmable Neural Circuits for Cloud Resource Management**

From Code to Weights investigates how Large Language Model (LLM) agents can transform conventional deterministic algorithms into programmable, fixed-weight neural circuits without gradient-based training. Instead of learning algorithmic behavior from examples, the agents construct computational architectures and explicitly synthesize their numerical weights and biases.

The project uses cloud workload placement as a case study to investigate the correctness, programmability, and computational efficiency of neural representations of conventional algorithms.

## Overview

The approach separates neural circuit construction from conventional model training. Given an algorithm specification and a reference implementation, an LLM agent constructs a neural architecture, synthesizes its numerical coefficients, and validates its behavior against the reference. Once constructed, the circuit executes independently, without requiring an LLM at runtime.

The project explores two complementary construction paradigms:

| Method | Description |
| --- | --- |
| **PA — Programmed Attention** | Joint construction of attention-based architectures and numerical coefficients. |
| **PM — Programmed MLP** | Joint construction of affine–ReLU architectures and numerical coefficients. |
| **S1 — Weight-Space Synthesis** | Staged construction with direct architectural specification. |
| **S2 — Weight-Space Synthesis** | Staged construction using numerical templates. |
| **S3 — Weight-Space Synthesis** | Staged construction allowing architectural alternatives and refinement. |

The project also investigates coefficient-only algorithmic adaptation and profiling-guided architectural optimizations, including compact and factorized representations where applicable.

## Cloud resource management algorithms

Three deterministic greedy workload-placement algorithms are considered:

| Algorithm | Description |
| --- | --- |
| **A — Conflict-aware placement** | Assigns workloads to hosts while respecting workload incompatibilities. |
| **B — Capacity-aware placement** | Extends conflict-aware placement with CPU and memory capacity constraints. |
| **C — Interference-aware placement** | Further incorporates workload–host eligibility, directional interference costs, and host activation costs. |

The neural circuits preserve the reference algorithms' placement decisions, recurrent state updates, termination behavior, and deterministic tie-breaking within the evaluated domain.

## Repository layout

| Path | Contents |
| --- | --- |
| [artifact/](artifact/) | Circuit source, frozen coefficient banks, reference implementations, test fixtures, experiment drivers, and analysis scripts. |
| [artifact/circuits/](artifact/circuits/) | Circuit registry, example scenarios, and expected state trajectories. |
| [artifact/models/](artifact/models/) | Serialized PyTorch transitions (`transition.pt2`) and their Python runners (`model.py`). |
| [data/](data/) | Azure packing trace and BenchPilot source datasets. [Data inventory and attribution](data/README.md). |
| [results/](results/) | Archived construction and synthesis trials, correctness records, and performance measurements. |
| [manuscript/README.md](manuscript/README.md) | Map from the paper's sections, tables, and figures to the underlying code and data. |

## Experimental results

The accompanying paper evaluates the construction methodologies and generated circuits using correctness tests and CPU/GPU performance benchmarks.

| Metric | Reported result |
| --- | --- |
| Weight-Space Synthesis construction success | 45/45 trials (100%) |
| Explicit Algorithmic Construction success | 26/30 trials (86.7%) |
| Independent construction trials | 75 |
| Additional numerical synthesis trials | 45/45 succeeded |
| Correctness evaluation | 900 scenarios and 88,500 state-transition checks per backend |
| Median GPU-resident speedup, optimized conflict-aware circuit | 1.71× |
| Median GPU-resident speedup, optimized capacity-aware circuit | 1.54× |
| Median reduction in peak incremental GPU memory, structured interference | 56.60× |

The speedups and memory reduction use the original S3 circuits as the baseline. The archived results also include separate comparisons against optimized conventional implementations.

## Run the frozen circuits

With Python 3.10 or 3.11, run from the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
cd artifact
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B artifact.py list
python -B artifact.py run C-S3
python -B artifact.py verify all
```

The circuit runner prints the decoded trajectory and its reference output. The verifier compares states and termination behavior for all 19 registered circuit fixtures. The frozen circuits run offline after dependency installation. See the [circuit guide](artifact/CIRCUITS.md) for scenario inputs and the [artifact README](artifact/README.md) for serialized-model instructions.

## Replay archived results

From the same `artifact/` directory, with the companion results present at `../results/`:

```sh
sha256sum --quiet -c SHA256SUMS
(cd ../results && sha256sum --quiet -c SHA256SUMS)
python -B artifact.py trials
python -B artifact.py correctness-records ../results
python -B artifact.py measurements ../results
```

These commands check the archived construction ledger, NumPy and CUDA correctness records, and GPU timing summaries. Use the [experiment catalog](artifact/EXPERIMENTS.md) for fresh benchmark runs, supported CUDA environments, trace preparation, and optional figure generation from the archived data.

## Paper and citation

If you use this work in your research, please cite the accompanying manuscript:

```bibtex
@unpublished{symeonides2026codetoweights,
  author = {Symeonides, Moysis},
  title  = {From Code to Weights: LLM-Assisted Synthesis of Programmable Neural Circuits for Cloud Resource Management},
  note   = {Manuscript},
  year   = {2026}
}
```

## Author

**Moysis Symeonides**  
Laboratory for Internet Computing (LInC), University of Cyprus
