import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_report import sample

ROOT = Path(__file__).resolve().parents[1]


def run_cli(args, cwd, code=None, stdout=subprocess.PIPE):
    env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT / 'src')
    command = [sys.executable, '-m', 'stridelens', *args] if code is None else [sys.executable, '-c', code, *args]
    return subprocess.run(command, cwd=cwd, env=env, stdout=stdout, stderr=subprocess.PIPE,
                          text=True, encoding='utf-8', errors='replace', timeout=30)


class CliTests(unittest.TestCase):
    def test_help_and_render_work_when_torch_import_is_forbidden(self):
        blocker = "import sys,runpy,importlib.abc;\nclass Block(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*args):\n  if name=='torch' or name.startswith('torch.'): raise RuntimeError('torch import forbidden')\nsys.meta_path.insert(0,Block());sys.argv=['stridelens']+sys.argv[1:];runpy.run_module('stridelens',run_name='__main__')"
        with tempfile.TemporaryDirectory() as d:
            result = run_cli(['--help'], d, blocker)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('render', result.stdout)
            Path(d, 'in.json').write_text(json.dumps(sample()), encoding='utf-8')
            result = run_cli(['render', 'in.json', '--out', 'out.html'], d, blocker)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(Path(d, 'out.html').is_file())

    def test_version_preserves_normal_output_and_status(self):
        from stridelens import __version__
        with tempfile.TemporaryDirectory() as d:
            result = run_cli(['--version'], d)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, '')
            self.assertEqual(result.stdout, f'stridelens {__version__}\n')

    def test_closed_stdout_for_parser_output_is_controlled_error(self):
        for args in (['--help'], ['--version'], ['demo', '--help'], ['render', '--help']):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as d:
                read_fd, write_fd = os.pipe()
                os.close(read_fd)
                try:
                    result = run_cli(args, d, stdout=write_fd)
                finally:
                    os.close(write_fd)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIsNone(result.stdout)
                self.assertIn('stridelens: could not write stdout', result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                self.assertNotIn('Exception ignored', result.stderr)

    def test_demo_makes_real_snapshot_and_preserves_existing_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            args = ['demo', '--out', 'demo.html', '--json', 'demo.json']
            result = run_cli(args, d)
            self.assertEqual(result.returncode, 0, result.stderr)
            before = Path(d, 'demo.html').read_bytes()
            s = json.loads(Path(d, 'demo.json').read_text(encoding='utf-8'))
            self.assertEqual(len(s['tensors']), 7)
            self.assertEqual([v['status'] for v in s['views']], ['rejected', 'accepted'])
            result = run_cli(args, d)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(Path(d, 'demo.html').read_bytes(), before)
            result = run_cli(args + ['--force'], d)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_summary_counts_only_pairs_the_report_calls_overlapping(self):
        with tempfile.TemporaryDirectory() as d:
            result = run_cli(['demo', '--out', 'demo.html', '--json', 'demo.json', '--summary'], d)
            self.assertEqual(result.returncode, 0, result.stderr)
            snapshot = json.loads(Path(d, 'demo.json').read_text(encoding='utf-8'))
            expected = sum(1 for pair in snapshot['pairs'] if pair['overlap'] == 'yes')
            self.assertNotEqual(expected, len(snapshot['pairs']),
                                'this test is worthless if every pair overlaps')
            self.assertIn(f"{len(snapshot['tensors'])} tensors, "
                          f"{len(snapshot['pairs'])} pairs compared, {expected} overlapping",
                          result.stdout)

    def test_invalid_and_missing_input_fail_without_output(self):
        with tempfile.TemporaryDirectory() as d:
            for content in [b'{}', b'not JSON', b'\xff', b'[' * 2000, b' ' * (4 * 1024 * 1024 + 1)]:
                Path(d, 'in.json').write_bytes(content)
                r = run_cli(['render', 'in.json', '--out', 'out.html'], d)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertFalse(Path(d, 'out.html').exists())
            r = run_cli(['render', 'absent.json', '--out', 'out.html'], d)
            self.assertEqual(r.returncode, 2)

    def test_demo_output_paths_must_differ(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_cli(['demo', '--out', 'same', '--json', 'same'], d)
            self.assertEqual(r.returncode, 2)
            self.assertFalse(Path(d, 'same').exists())

    def test_invalid_schema_never_prints_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'in.json').write_text('null', encoding='utf-8')
            r = run_cli(['render', 'in.json', '--out', 'out.html'], d)
            self.assertEqual(r.returncode, 2)
            self.assertNotIn('Traceback', r.stderr)

    def test_closed_stdout_after_report_publication_exits_two_without_traceback(self):
        close_stdout = (
            "import os,runpy,sys\n"
            "os.close(sys.stdout.fileno())\n"
            "sys.argv=['stridelens']+sys.argv[1:]\n"
            "runpy.run_module('stridelens',run_name='__main__')\n"
        )
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'in.json').write_text(json.dumps(sample()), encoding='utf-8')
            result = run_cli(['render', 'in.json', '--out', 'out.html'], d, close_stdout)
            self.assertTrue(Path(d, 'out.html').is_file())
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('stridelens:', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertNotIn('Exception ignored', result.stderr)


if __name__ == '__main__':
    unittest.main()
