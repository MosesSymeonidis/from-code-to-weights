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

## Neural circuit artifacts

The model artifacts use the following file formats:

| File | Description |
| --- | --- |
| `model.py` | Python implementation of a fixed-weight neural circuit. |
| `transition.pt2` | Exported PyTorch representation of the circuit's recurrent state transition. |

The exported transitions are designed to operate on encoded placement inputs and execution state. Input dimensions, supported configurations, and state representations depend on the specific algorithm and circuit variant.

## Experimental results

The accompanying paper evaluates the construction methodologies and generated circuits using correctness tests and CPU/GPU performance benchmarks.

| Metric | Reported result |
| --- | --- |
| Weight-Space Synthesis construction success | 45/45 trials (100%) |
| Explicit Algorithmic Construction success | 26/30 trials (86.7%) |
| Independent construction trials | 75 |
| Additional numerical synthesis trials | 45 |
| Correctness evaluation | 900 scenarios and 88,500 state-transition checks |
| Median GPU-resident speedup, optimized conflict-aware circuit | 1.71× |
| Median GPU-resident speedup, optimized capacity-aware circuit | 1.54× |
| Median reduction in peak incremental GPU memory, structured interference | 56.60× |

The performance improvements are relative to the original neural circuits, not to all conventional baselines. Optimized conventional implementations remain competitive, while neural circuits achieve end-to-end advantages in selected configurations.

## Execution and reproducibility

The study evaluates NumPy CPU, PyTorch CPU, eager CUDA, and compiled CUDA execution (`torch.compile`), as applicable to each circuit. Running the Python implementations or loading exported transitions requires Python and the relevant dependencies, including PyTorch. CUDA execution additionally requires a compatible NVIDIA GPU and CUDA-enabled PyTorch installation.

The exact input encoding, supported shapes, execution interface, and dependencies should be checked against the corresponding model implementation. No LLM or LLM API key is required to execute an already constructed circuit.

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
