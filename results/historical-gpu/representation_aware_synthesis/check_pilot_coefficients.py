"""Reproduce the exploratory affine/ReLU coefficient checks."""
from itertools import product
import json
from pathlib import Path

import numpy as np

PILOTS = Path(__file__).resolve().parent / "codex_pilots"


def affine(spec, *values):
    return sum(weight * value for weight, value in zip(spec["weights"], values, strict=True)) + spec["bias"]


def gate(spec, *values):
    hidden = [max(0, affine(node, *values)) for node in spec["relu"]]
    return affine(dict(weights=spec["output_weights"], bias=spec["output_bias"]), *hidden)


def check_a(bank):
    cases = 0
    for bitmask in product((0, 1), repeat=5):
        counts = [0 if available else i + 1 for i, available in enumerate(bitmask)]
        prefix = bank["prefix_or"]["empty_prefix"]
        result = []
        for count in counts:
            legal = max(0, affine(bank["availability"], count))
            result.append(max(0, affine(bank["first_host"], legal, prefix)))
            hidden = max(0, affine(bank["prefix_or"]["hidden"], prefix, legal))
            prefix = affine(bank["prefix_or"]["readout"], prefix, legal, hidden)
        expected = [int(bit and not any(bitmask[:i])) for i, bit in enumerate(bitmask)]
        assert result == expected
        cases += 1
    for count, bit in product(range(257), (0, 1)):
        assert affine(bank["CounterAddAffine"], count, bit) == count + bit
        cases += 1
    return cases


def check_b(bank):
    cases = 0
    for blocked, residual, need, residual2, need2 in product((0, 1), range(5), range(5), range(5), range(5)):
        slacks = [affine(bank["slack"], residual, need), affine(bank["slack"], residual2, need2)]
        fits = [gate(bank["nonnegative_step"], s) for s in slacks]
        result = gate(bank["three_way_legality"], gate(bank["unblocked"], blocked), *fits)
        assert result == (not blocked and residual >= need and residual2 >= need2)
        assert affine(bank["subtract"], residual, need) == residual - need
        cases += 1
    for left, right in product((0, 1), repeat=2):
        assert gate(bank["boolean_or"], left, right) == (left or right)
        assert gate(bank["first_host"], left, right) == (left and not right)
        assert affine(bank["cursor_increment"], 3, left) == 3 + left
        cases += 1
    return cases


def threshold(bank, key, value):
    spec = bank["ThresholdStep"]
    head = spec[key]
    hidden = np.maximum(0, np.asarray(spec["hidden_weights"])[:, 0] * value + head["hidden_bias"])
    return int(np.asarray(head["readout_weights"])[0] @ hidden + head["readout_bias"][0])


def rival(bank, host, competitor, host_score, competitor_score, multiplier):
    spec = bank["RivalDifference"]
    delta = (np.asarray(spec["weights"])[0] @ [host_score, competitor_score] + spec["bias"][0])
    arm = "g_less_than_h" if competitor < host else "g_greater_than_h"
    return int(competitor != host and threshold(bank, spec[arm].split(".")[1], multiplier * delta))


def check_c(bank):
    witness = (0, 1, 2, 3)
    assert bank["RivalDifference"]["threshold_input"] == "negative of the affine output"
    assert rival(bank, *witness, -1) == 1
    patch = json.loads((PILOTS / "C" / "refinement_patch.json").read_text())
    multiplier = patch["rival_delta_multiplier"]
    cases = 0
    for host, competitor, host_score, competitor_score in product(range(4), range(4), range(-4, 5), range(-4, 5)):
        expected = int(host != competitor and (competitor_score, competitor) < (host_score, host))
        assert rival(bank, host, competitor, host_score, competitor_score, multiplier) == expected
        cases += 1
    return cases


if __name__ == "__main__":
    results = {}
    for algorithm, check in zip("ABC", (check_a, check_b, check_c), strict=True):
        bank = json.loads((PILOTS / algorithm / "coefficients_response.json").read_text())
        results[algorithm] = check(bank)
    print(json.dumps({"scope": "primitive development checks", "passed": results,
                      "C_initial_witness_failed": True}, indent=2))
