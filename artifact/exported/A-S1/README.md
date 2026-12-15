# A-S1: pair-v2

Algorithm: A
Method: S1
Frozen checkpoint: A-S1v2-3

The executable source is `outputs/phase10/circuit.py`. `architecture.py`
is a byte-identical inspection copy, not a separate runnable model.
`coefficients.json` is the exact JSON value at pointer
`/0/weights` in `outputs/correctness_evaluation/extension/checkpoints.json`.
The original bank and original implementation remain present in their source layout.
For PA/PM the original executable initializes its frozen weights internally; the
archived bank is provided for inspection. For S3-Opt the archived refinement
patch is included separately and the historical dispatcher applies it.
The JSON AST and DOT static call graph are source-derived representations, not
a fully lowered tensor computational graph. See `CIRCUITS.md` for the
shared input contract, recurrent-state semantics and numerical limitations.

## Verify the circuit

Use Python 3.10 or 3.11. Install the original pinned dependencies:

    python -m pip install -r requirements.txt

    python -B run.py
    sha256sum -c SHA256SUMS

The fixture check runs offline on CPU and requires exact agreement with both
the conventional reference and the archived expected trajectory. To run a
compatible custom JSON scenario, use `python -B run.py path/to/scenario.json`.
A custom input is checked against the conventional reference, not the default
fixture. The copied `artifact.py` supports this circuit's inspect/run/verify
commands; the full research-data reproduction commands require the main artifact.
No new synthesis or benchmark experiment is performed.
