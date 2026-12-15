# From Code to Weights

Author-review reproducibility package for *From Code to Weights: LLM-Assisted Synthesis of Programmable Neural Circuits for Cloud Resource Management*. The [paper-to-evidence map](../manuscript/README.md) identifies the evaluation being reproduced.

## CPU quick start

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps .
python -B artifact.py list
python -B artifact.py inspect C-S3
OPENBLAS_NUM_THREADS=1 python -B artifact.py run C-S3
OPENBLAS_NUM_THREADS=1 python -B artifact.py verify all
python -B artifact.py trials
sha256sum -c SHA256SUMS
```

Run from the root of the executable checkout. Individual examples are in `circuits/`; supply a compatible scenario with `--input example.json`. The `run` command prints the decoded trajectory and oracle. The `verify` command compares each state and exit status, including the fixture's terminal behavior. See [CIRCUITS.md](CIRCUITS.md) for numerical contracts. The optional CPU Dockerfile runs the same smoke checks.

## Export a frozen circuit

```sh
python artifact.py export A-S3 exported/A-S3
cd exported/A-S3
python -B run.py
sha256sum -c SHA256SUMS
```

The `export` command accepts all 19 circuit IDs listed by `artifact.py list`.
It creates a portable CPU replay bundle, refusing to overwrite an existing
destination. Each bundle contains the original implementation and bank in their
historical source layout, inspection copies (`architecture.py`, `architecture.json`,
`architecture.dot`, `coefficients.json`), an example, archived trajectory,
runtime dependencies, a provenance manifest, and file checksums.
Shared source dependencies and original record bundles may contain other circuits.
The command verifies the CPU fixture before publishing the directory; it does not
run a synthesis trial or performance benchmark. S3-Opt needs CPU PyTorch installed.
The root AST and static call graph are not a fully lowered tensor graph.

## Operator-level neural circuit exports

All 19 registered circuits have derived executable, fixed-fixture-shape,
single-transition PyTorch graphs (20 graphs including both C-S3-Opt modes).
They are stored in `circuits/networks/` and copied into `network/` during export.

```sh
python artifact.py export all exported
```

For the supplied serialized graph files, install PyTorch 2.10.0 (CPU).
The original pinned experiment environment remains separate.

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python exported/A-S3/network/model.py
python exported/C-S3-Opt/network/structured/model.py
python exported/C-S3-Opt/network/arbitrary/model.py
```

Each graph directory contains a serialized `transition.pt2`, standalone
`model.py`, machine-readable operator graph with arguments, tensor shapes
and recurrent edges, DOT and SVG views, named archived coefficients,
exact lifted tensor constants, archived decoded trajectory, tensor fixtures,
and verification metadata. Scalar weights in optimized circuits can appear
directly as operator literals. The original source and bank are unchanged.
The graphs expose one tick; the recurrence driver feeds the next state back.
These are shape-specific derived exports, not independently synthesized
networks or historical GPU performance evidence.

To regenerate a graph in a compatible PyTorch environment:

```sh
python circuits/network_export.py A-S3 regenerated/A-S3
python circuits/network_export.py C-S3-Opt regenerated/C-structured --variant structured
python circuits/network_export.py C-S3-Opt regenerated/C-arbitrary --variant arbitrary
```

Graphviz is optional for generating SVGs. Named archived weight arrays are for
inspection; changing a separate NPZ does not change the embedded PT2 graph.
Use the original source and coefficient bank to investigate modifications.
See `NETWORK_EXPORT_VERIFICATION.md` for checks and limitations.

## Replay archived results

Extract the companion research-data ZIP in its own directory. Point the commands at the directory containing `s3opt-final/`.

```sh
python -B artifact.py correctness-records /path/to/from-code-to-weights-research-data
python -B artifact.py measurements /path/to/from-code-to-weights-research-data
python -B artifact.py figures /path/to/from-code-to-weights-research-data regenerated
```

The measurement check uses the archived canonical exports. Figure generation writes to a new destination. The source plot scripts are included. See the [experiment catalog](EXPERIMENTS.md) for the other historical analyses, build prerequisites, and trace acquisition.

## Repeat deterministic execution

The lightweight checks execute frozen banks independently of model services. Timing and CUDA commands in the experiment catalog are for deliberate repeat executions. For the original final S3-Opt protocol, use the historical T4 stack (Python 3.10, NumPy 1.26.4, Torch 2.5.1+cu124, Triton 3.1, compatible NVIDIA driver, and a C compiler). The earlier §6.3 trace evaluation specifies Torch 2.9.1+cu128. Use fresh output roots for deliberate repetitions. Hardware timings vary with platform, compilation and admission.

The archived construction orchestration is historical evidence. Its launch entry points start new stochastic provider calls. The quick start and replay commands are offline after dependencies are installed. There is no new LLM trial required to execute the frozen circuits.

See [provenance](SOURCE_PROVENANCE.jsonl), [human and AI contributions](HUMAN_AI_CONTRIBUTIONS.md), [third-party attribution](THIRD_PARTY.md), [audit](ARTIFACT_AUDIT.md), and [verification](ARTIFACT_VERIFICATION.md).
