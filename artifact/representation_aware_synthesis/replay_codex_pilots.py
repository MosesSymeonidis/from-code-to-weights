"""Translate and replay the exploratory Codex designs on bounded development cases."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from check_pilot_coefficients import PILOTS, affine, gate, threshold
from profile_original import case, oracle
from dataset import make

HERE = Path(__file__).resolve().parent


def read_bank(algorithm):
    return json.loads((PILOTS / algorithm / "coefficients_response.json").read_text())


def prefix_pick(legal, emit, combine):
    prefix = 0
    chosen = []
    for bit in legal:
        chosen.append(emit(int(bit), prefix))
        prefix = combine(prefix, int(bit))
    return np.flatnonzero(chosen)


def weighted_pick(bank, scores, legal, patch):
    n = len(scores)
    spec = bank["RivalDifference"]
    coeff = np.asarray(spec["weights"])[0]
    diff = patch * (coeff[0] * scores[:, None] + coeff[1] * scores[None, :] + spec["bias"][0])
    spec = bank["ThresholdStep"]
    head = spec["strictly_positive"]
    # Add one on the inclusive branch. Equality on the diagonal has no rival.
    idx = np.arange(n)
    shifted = diff + (idx[None, :] < idx[:, None])
    slopes = np.asarray(spec["hidden_weights"]).reshape(2, 1, 1)
    activated = np.maximum(0, slopes * shifted + np.asarray(head["hidden_bias"]).reshape(2, 1, 1))
    rival = (np.einsum("i,ihg->hg", np.asarray(head["readout_weights"])[0], activated)
             + head["readout_bias"][0])
    np.fill_diagonal(rival, 0)
    meet = bank["BooleanMeet"]["legal_rival_mask"]
    blocked = np.maximum(0, meet["weights"][0][0] * legal + meet["weights"][0][1] * rival
                         + meet["bias"][0]).sum(1)
    winner = bank["WinnerReadout"]
    return np.flatnonzero([
        max(0, affine(dict(weights=winner["weights"][0], bias=winner["bias"][0]),
                      bit, threshold(bank, "zero_on_nonnegative_counts", count)))
        for bit, count in zip(legal, blocked, strict=True)])


def replay(item, algorithm, bank, factors=None, patch=1):
    """Orchestrator translation of pilot artifacts, using exact bounded integers."""
    graph, order = np.asarray(item["graph"]), item["order"]
    demands, balance = np.array(item["demand"]), np.array(item["capacities"])
    n, m = len(order), len(balance)
    placements = np.full(n, -1)
    blocked = np.zeros((n, m), dtype=np.int64)
    forward = [list(np.flatnonzero(row)) for row in graph]
    positions = {i: k for k, i in enumerate(order)}
    forward = [[j for j in js if positions[j] > positions[i]] for i, js in enumerate(forward)]
    pointer, status = 0, "running"
    rx_hist = np.zeros((m, 8), dtype=np.int64) if factors is not None else None
    tx_hist = np.zeros_like(rx_hist) if rx_hist is not None else None
    costs = ({tuple(key): value for *key, value in item["costs"]}
             if algorithm == "C" and factors is None else None)
    if factors is not None:
        tx, rx = factors
        residues = np.arange(8)
    trace = []
    for _ in range(n + 1):
        if status == "running":
            i = order[pointer]
            if algorithm == "A":
                def combine(left, right):
                    hidden = max(0, affine(bank["prefix_or"]["hidden"], left, right))
                    return affine(bank["prefix_or"]["readout"], left, right, hidden)

                legal = [max(0, affine(bank["availability"], k)) for k in blocked[i]]
                chosen = prefix_pick(legal, lambda a, p: max(0, affine(bank["first_host"], a, p)), combine)
            elif algorithm == "B":
                legal = []
                for h in range(m):
                    fits = [gate(bank["nonnegative_step"], affine(bank["slack"], r, d))
                            for r, d in zip(balance[h], demands[i], strict=True)]
                    legal.append(gate(bank["three_way_legality"], gate(bank["unblocked"], blocked[i, h]), *fits))
                chosen = prefix_pick(legal, lambda a, p: gate(bank["first_host"], a, p),
                                     lambda a, b: gate(bank["boolean_or"], a, b))
            else:
                legal, scores = [], []
                for h in range(m):
                    members = np.flatnonzero(placements == h)
                    if factors is None:
                        directions = [[(i, j, h) for j in members], [(j, i, h) for j in members]]
                        sums = [sum(costs.get(key, 0) for key in direction) for direction in directions]
                        missing = sum(key not in costs for direction in directions for key in direction)
                    else:
                        sums = [rx_hist[h] @ ((tx[i, h] + residues) % 8),
                                tx_hist[h] @ ((residues + rx[i, h]) % 8)]
                        missing = 0
                    spec = bank["CapacitySlack"]
                    slack = np.asarray(spec["weights"]) @ [*balance[h], *demands[i]] + spec["bias"]
                    fits = [threshold(bank, "nonnegative", x) for x in slack]
                    clear = threshold(bank, "zero_on_nonnegative_counts", graph[i, members].sum())
                    observed = threshold(bank, "zero_on_nonnegative_counts", missing)
                    meet = bank["BooleanMeet"]["host_legality"]
                    legal.append(max(0, affine(dict(weights=meet["weights"][0], bias=meet["bias"][0]),
                                               item["eligible"][i][h], *fits, clear, observed)))
                    score = bank["ScoreReadout"]
                    empty = threshold(bank, "zero_on_nonnegative_counts", len(members))
                    scores.append(affine(dict(weights=score["weights"][0], bias=score["bias"][0]),
                                         *sums, empty * item["penalty"]))
                chosen = weighted_pick(bank, np.asarray(scores), np.asarray(legal), patch)
            if chosen.size == 0:
                status = "dead_end"
            else:
                assert chosen.size == 1
                h = chosen.item()
                placements[i] = h
                if algorithm == "A":
                    for j in forward[i]:
                        blocked[j, h] = affine(bank["CounterAddAffine"], blocked[j, h], 1)
                elif algorithm == "B":
                    blocked[:, h] = [gate(bank["boolean_or"], old, edge)
                                     for old, edge in zip(blocked[:, h], graph[i], strict=True)]
                    balance[h] = [affine(bank["subtract"], r, d)
                                  for r, d in zip(balance[h], demands[i], strict=True)]
                else:
                    balance[h] -= demands[i]
                    if factors is not None:
                        tx_hist[h, tx[i, h]] += 1
                        rx_hist[h, rx[i, h]] += 1
                pointer = affine(bank["cursor_increment"], pointer, 1) if algorithm == "B" else pointer + 1
                status = "done" if pointer == n else "running"
        trace.append((tuple(int(x) for x in placements), int(pointer), status,
                      tuple(tuple(int(x) for x in row) for row in balance)))
    return trace


def development_cases():
    for algorithm in "CAB":
        for ordinal in range(32):
            n, m = ([(4, 2), (6, 8), (8, 3), (16, 16)])[ordinal % 4]
            seed = 26713000 + "CAB".index(algorithm) * 100 + ordinal
            item = make("4" + algorithm.lower(), n, m, seed, "dense" if ordinal % 3 == 0 else "mixed")
            item["id"] = f"pilot-dev-{algorithm}-{seed}"
            factors = None
            if algorithm == "C":
                rng = np.random.default_rng(seed)
                item["eligible"] = (rng.random((n, m)) > .2).tolist()
                if ordinal % 2:
                    factors = rng.integers(8, size=(n, m)), rng.integers(8, size=(n, m))
                    tx, rx = factors
                    item["costs"] = [[i, j, h, int((tx[i, h]+rx[j, h]) % 8)]
                                     for i in range(n) for j in range(n) if i != j for h in range(m)]
            yield algorithm, item, factors


def main():
    directory = HERE / "codex_pilots"
    patch = json.loads((directory / "C/refinement_patch.json").read_text())["rival_delta_multiplier"]
    rows = []
    totals = Counter()
    for algorithm, item, factors in development_cases():
        bank = read_bank(algorithm)
        n, m = len(item["order"]), len(item["capacities"])
        seed = item["seed"]
        reference = oracle(case(item))
        observed = replay(item, algorithm, bank, factors, patch)
        rows.append(dict(id=item["id"], seed=seed, algorithm=algorithm, n=n, m=m,
                         domain="structured" if factors is not None else "ordinary",
                         expected=reference, observed=observed, exact=reference == observed))
        totals[f"{algorithm}_exact"] += reference == observed
        totals[f"{algorithm}_states"] += sum(a == b for a,b in zip(reference, observed, strict=True))
        totals[f"{algorithm}_{reference[-1][2]}"] += 1
    temp = directory / "development_traces.tmp"
    temp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    temp.replace(directory / "development_traces.jsonl")
    print(json.dumps(totals, indent=2))
    assert all(r["exact"] for r in rows)


if __name__ == "__main__":
    main()
