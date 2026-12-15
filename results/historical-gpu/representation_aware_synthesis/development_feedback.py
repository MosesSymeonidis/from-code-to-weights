"""Orchestrator-only development corpus exporter and deterministic trace scorer."""
import argparse
import json
from pathlib import Path

from profile_original import case, oracle
from replay_codex_pilots import development_cases


def canonical(obj):
    return json.loads(json.dumps(obj))


def cases_for(algorithm):
    return sorted(((item, factors) for label, item, factors in development_cases() if label == algorithm),
                  key=lambda pair: pair[0]["id"])


def export(algorithm, destination):
    with destination.open("x") as stream:
        for item, factors in cases_for(algorithm):
            inputs = dict(item)
            # Witness is only a generator annotation.
            inputs.pop("witness")
            if factors is not None:
                inputs.pop("costs")
                inputs["tx"], inputs["rx"] = [a.tolist() for a in factors]
                inputs["interference_kind"] = "azure_mod8"
            else:
                inputs["interference_kind"] = "pair_observations" if algorithm == "C" else "unused"
            stream.write(json.dumps(inputs, separators=(",", ":")) + "\n")


def score(algorithm, submissions):
    allowed = dict((item["id"], item) for item, _ in cases_for(algorithm))
    traces = {}
    for row in submissions:
        name = row["id"]
        if name in traces or name not in allowed:
            raise ValueError(f"duplicate or unknown development ID: {name}")
        traces[name] = row["trace"]
    sentinel = {"missing": True}
    for name, item in allowed.items():
        expected = canonical(oracle(case(item)))
        observed = traces.get(name, [])
        for tick in range(max(len(expected), len(observed))):
            want = expected[tick] if tick < len(expected) else sentinel
            got = observed[tick] if tick < len(observed) else sentinel
            if want != got:
                return dict(result="COUNTEREXAMPLE", case_id=name, tick=tick, expected=want, observed=got)
    return dict(result="DEVELOPMENT_EXACT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "score"))
    parser.add_argument("algorithm", choices=tuple("ABC"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.algorithm, args.file)
    else:
        with args.file.open() as stream:
            print(json.dumps(score(args.algorithm, map(json.loads, stream))))


if __name__ == "__main__":
    main()
