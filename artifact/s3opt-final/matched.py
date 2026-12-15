"""Re-run complete matched sessions using a separate conventional baseline revision."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
import revised_worker as prior

source=Path(prior.__file__).read_text()
source=source.replace("from check_batched_pilots import banks",
    "from check_batched_pilots import banks\nfrom direct_fixed import fixed_direct_step\nfrom oracle import reference as scale_reference")
source=source.replace("step = direct_step(a, mode)","step = fixed_direct_step(direct_step, a, mode)")
source=source.replace(
    'step = batched.compile_transition(step, not direct and a == "C" and not structured and device == "cpu")',
    '''if a == "B" and not direct and len(items[0]["capacities"]) == 256 and os.environ.get("S3OPT_B_OPTIONS"):
            options = json.loads(os.environ["S3OPT_B_OPTIONS"])
            step = torch.compile(step, backend="inductor", fullgraph=True, dynamic=False, options=options)
        else:
            step = batched.compile_transition(step, not direct and a == "C" and not structured and device == "cpu")''')
source=source.replace('if args.suite == "azure" and a in "BC":','if args.suite == "azure" and a in "BC" and m <= 256:')
source=source.replace('        for name in jobs:\n',
    '''        if m > 256:
            jobs = ["compact-inductor", "s3-opt-inductor"]
        for name in jobs:
''',1)
source=source.replace('harness_revision=3','harness_revision=4')
source=source.replace('log("session", harness_revision=4,','log("session", harness_revision=4, baseline_revision="integer-pointer", b_compile_options=json.loads(os.environ.get("S3OPT_B_OPTIONS") or "{}"),')
# Larger-host pilot requires agreement with an independently stepped native reference.
source=source.replace('    expected = [old.reference(x, a, x.get("factors")) for x in items]',
    '    expected = [scale_reference(x, a, x.get("factors")) for x in items]')
source=source.replace('    trace_hashes =', '''    if m > 256 and python_run(python_prepare(items), a, True) != expected:
        raise ValueError("Independent native reference mismatch")
    trace_hashes =''')
exec(compile(source,prior.__file__,"exec"),globals())
