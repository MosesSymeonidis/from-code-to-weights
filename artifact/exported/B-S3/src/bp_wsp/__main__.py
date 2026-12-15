import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
commands = parser.add_subparsers(dest='command', required=True)
audit_cmd = commands.add_parser('audit')
audit_cmd.add_argument('--data-root', type=Path, default=Path('.'))
audit_cmd.add_argument('--output-dir', type=Path, default=Path('outputs/audit'))
bench_cmd = commands.add_parser('benchmark-baselines')
bench_cmd.add_argument('--audit-dir', type=Path, default=Path('outputs/audit'))
bench_cmd.add_argument('--output-dir', type=Path, default=Path('outputs/phase3'))
commands.add_parser('verify-phase4a')
commands.add_parser('verify-phase4b')
commands.add_parser('verify-phase4c')
commands.add_parser('evaluate-phase5')
args = parser.parse_args()
if args.command == 'audit':
    from .audit import audit
    audit(args.data_root.resolve(), args.output_dir.absolute())
elif args.command == 'verify-phase4a':
    from .wsp.verification import run
    run(Path('outputs/phase4a'))
elif args.command == 'verify-phase4b':
    from .wsp.capacity_verification import run
    run(Path('outputs/phase4b'))
elif args.command == 'verify-phase4c':
    from .wsp.interference_verification import run
    run(Path('outputs/phase4c'))
elif args.command == 'evaluate-phase5':
    from .evaluation import run
    run(Path('outputs/phase5'))
else:
    from .benchmark import run
    if args.output_dir.resolve() != Path('outputs/phase3').resolve():
        parser.error('Phase 3 output must be outputs/phase3')
    run(args.output_dir, args.audit_dir)
