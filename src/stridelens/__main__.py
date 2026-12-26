"""Offline command line interface."""
import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .report import atomic_write, write_report
from .schema import MAX_JSON_BYTES

_EXAMPLES = """examples:
  stridelens demo --out report.html --summary
  stridelens render snapshot.json --out report.html
"""


def _write(stream, text) -> bool:
    try:
        stream.write(text)
        stream.flush()
        return True
    except (AttributeError, OSError, ValueError):
        if stream is sys.stdout:
            # Prevent interpreter shutdown from retrying a failed stdout flush.
            sys.stdout = open(os.devnull, 'w')
        return False


class Parser(argparse.ArgumentParser):
    def _print_message(self, message, file=None):
        if not _write(sys.stdout if file is None else file, message):
            raise BrokenPipeError('cannot write stdout')


def _summarize(snapshot):
    """What the snapshot found, in the space of a terminal line.

    The report is the product; this view answers the question a reader actually has:
    how many pairs share memory, and by how much.
    """
    tensors = snapshot.get('tensors') or []
    pairs = snapshot.get('pairs') or []
    # 'overlap' is the string 'yes'/'no', not a boolean: a truthiness test counts every pair.
    overlapping = [pair for pair in pairs if pair.get('overlap') == 'yes']
    lines = [f"{len(tensors)} tensors, {len(pairs)} pairs compared, "
             f"{len(overlapping)} overlapping"]
    for pair in overlapping[:3]:
        lines.append(f"  {pair.get('a')} <-> {pair.get('b')}: "
                     f"{pair.get('overlap_bytes')} bytes, basis {pair.get('basis')}")
    if len(overlapping) > 3:
        lines.append(f"  ... {len(overlapping) - 3} more in the report")
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = Parser(
        prog='stridelens',
        description='Read-only tensor layout evidence. No server or model needed.',
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', action='version', version='stridelens ' + __version__)
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='generate an offline report from real synthetic CPU tensors')
    demo.add_argument('--out', default='stridelens-demo.html')
    demo.add_argument('--json', dest='json_out')
    demo.add_argument('--summary', action='store_true',
                      help='print what the snapshot found instead of only the status line')
    render = commands.add_parser('render', help='render a saved snapshot without importing PyTorch')
    render.add_argument('input')
    render.add_argument('--out', required=True)
    for sub in (demo, render):
        sub.add_argument('--force', action='store_true', help='replace existing output explicitly')
    try:
        args = parser.parse_args(argv)
        outputs = [Path(args.out)]
        if args.command == 'demo' and args.json_out:
            outputs.append(Path(args.json_out))
        if len({p.resolve() for p in outputs}) != len(outputs):
            raise ValueError('HTML and JSON output paths must differ')
        if not args.force and any(p.exists() for p in outputs):
            raise FileExistsError('output exists; use --force to replace it')
        if args.command == 'demo':
            from .demo import demo_snapshot
            snapshot = demo_snapshot()
        else:
            if Path(args.input).resolve() in {p.resolve() for p in outputs}:
                raise ValueError('input and output paths must differ')
            with open(args.input, 'rb') as stream:
                data = stream.read(MAX_JSON_BYTES + 1)
            if len(data) > MAX_JSON_BYTES:
                raise ValueError('snapshot exceeds 4 MiB')
            snapshot = json.loads(data.decode('utf-8'))
        write_report(snapshot, args.out, overwrite=args.force)
        if args.command == 'demo' and args.json_out:
            atomic_write(args.json_out, json.dumps(snapshot, indent=2, ensure_ascii=True, allow_nan=False) + '\n', overwrite=args.force)
        # Keep status ASCII-only for Windows consoles; supplied paths need not be echoed.
        status = ('Report written. Open the HTML file locally; it makes no network requests.\n'
                  if not getattr(args, 'summary', False) else _summarize(snapshot))
        if not _write(sys.stdout, status):
            print('stridelens: could not write status to stdout', file=sys.stderr)
            return 2
        return 0
    except BrokenPipeError:
        print('stridelens: could not write stdout', file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, RecursionError) as exc:
        detail = str(exc).encode('ascii', 'backslashreplace').decode('ascii')
        print(f'stridelens: {detail}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
