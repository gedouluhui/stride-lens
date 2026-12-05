import json
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path, PurePosixPath

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from scripts import check_docs, check_sdist
from scripts.check_docs import check_install_contract

import stridelens

ROOT = Path(__file__).resolve().parents[1]


class ReleaseMetadataTests(unittest.TestCase):
    def test_release_metadata_runtime_docs_and_demo_match_current_version(self):
        project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
        version = project['version']
        self.assertEqual(stridelens.__version__, version)
        self.assertEqual(project['dependencies'], [])
        self.assertIn('torch', project['optional-dependencies']['capture'][0])
        self.assertEqual(project['urls']['Homepage'],
                         f'https://github.com/gedouluhui/stride-lens/releases/tag/v{version}')
        command = ('python -m pip install "https://github.com/gedouluhui/stride-lens/'
                   f'releases/download/v{version}/stridelens-{version}-py3-none-any.whl"')
        for name in ('README.md', 'README.zh-CN.md'):
            with self.subTest(name=name):
                text = (ROOT / name).read_text(encoding='utf-8')
                self.assertIn(command, text)
                self.assertIn("python -m pip install '.[capture]'", text)
                self.assertIn('torch>=2.5,<3', text)
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        self.assertIn(f'python scripts/check_sdist.py dist/stridelens-{version}.tar.gz', readme)
        snapshot = json.loads((ROOT / 'docs/demo.json').read_text(encoding='utf-8'))
        self.assertEqual(snapshot['producer']['version'], version)
        html = (ROOT / 'docs/demo.html').read_text(encoding='utf-8')
        embedded = re.search(r'<script id="snapshot-data" type="application/json">(.*?)</script>', html, re.S)
        self.assertIsNotNone(embedded)
        self.assertEqual(json.loads(embedded.group(1))['producer']['version'], version)
        changelog = (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
        self.assertIn('## Unreleased', changelog)
        self.assertIn(f'## {version} — 2026-11-30', changelog)


PYPROJECT = """[project]
dependencies = []

[project.optional-dependencies]
capture = ["torch>=2.5,<3"]
browser = ["playwright>=1.49,<2"]
"""


def quickstart(install_command):
    return f"""### Install
```sh
{install_command}
python -m stridelens demo --out demo.html --json demo.json
```
"""


class InstallContractTests(unittest.TestCase):
    def test_capture_install_resolves_torch_from_declared_extra(self):
        self.assertEqual(check_install_contract(quickstart("python -m pip install '.[capture]'"), PYPROJECT), [])

    def test_core_install_does_not_satisfy_demo_dependency_contract(self):
        errors = check_install_contract(quickstart('python -m pip install .'), PYPROJECT)
        self.assertTrue(errors)
        self.assertIn('.[capture]', '\n'.join(errors))

    def test_benign_pip_options_do_not_hide_capture_install(self):
        for command in (
            "python -m pip install --upgrade '.[capture]'",
            "python -m pip install '.[capture]' --no-cache-dir",
            "python -m pip install --index-url https://example.invalid/simple '.[capture]'",
        ):
            with self.subTest(command=command):
                self.assertEqual(check_install_contract(quickstart(command), PYPROJECT), [])

    def test_pip_options_cannot_bypass_capture_or_dependency_contract(self):
        cases = (
            ("python -m pip install '.[capture]' --no-deps", '--no-deps'),
            ("python -m pip install --no-deps '.[capture]'", '--no-deps'),
            ("python -m pip install --no-deps .", '--no-deps'),
            ("python -m pip install . --no-deps", '--no-deps'),
            ("python -m pip install -e .", '.[capture]'),
            ("python -m pip install --editable '.[browser]'", '.[capture]'),
            ("python -m pip install -e '.[capture]' --no-deps", '--no-deps'),
            ("python -m pip install --editable=.", '.[capture]'),
        )
        for command, expected in cases:
            with self.subTest(command=command):
                errors = check_install_contract(quickstart(command), PYPROJECT)
                self.assertTrue(errors, 'unsafe demo install was silently accepted')
                self.assertIn(expected, '\n'.join(errors))

    def test_capture_extra_must_declare_torch(self):
        metadata = PYPROJECT.replace('capture = ["torch>=2.5,<3"]', 'capture = []')
        errors = check_install_contract(quickstart("python -m pip install '.[capture]'"), metadata)
        self.assertTrue(errors)
        self.assertIn('capture', '\n'.join(errors))

    def test_torch_must_remain_out_of_core_dependencies(self):
        metadata = PYPROJECT.replace('dependencies = []', 'dependencies = ["torch>=2.5,<3"]')
        errors = check_install_contract(quickstart("python -m pip install '.[capture]'"), metadata)
        self.assertTrue(errors)
        self.assertIn('core', '\n'.join(errors))

    def test_repository_quickstarts_select_capture_extra(self):
        metadata = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
        for relative in ('README.md', 'README.zh-CN.md'):
            with self.subTest(document=relative):
                readme = (ROOT / relative).read_text(encoding='utf-8')
                self.assertEqual(check_install_contract(readme, metadata), [])


class SdistDocsTests(unittest.TestCase):
    def test_archive_contract_includes_every_docs_checker_input(self):
        missing = set(check_docs.REQUIRED_FILES) - set(check_sdist.REQUIRED)
        self.assertEqual(missing, set())

    def test_docs_checker_runs_from_extracted_sdist(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            output = work / 'dist'
            build = subprocess.run(
                [sys.executable, '-m', 'build', '--sdist', '--no-isolation', '--outdir', str(output)],
                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120,
            )
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            archives = list(output.glob('*.tar.gz'))
            self.assertEqual(len(archives), 1, archives)
            archive = archives[0]
            contract = subprocess.run(
                [sys.executable, 'scripts/check_sdist.py', str(archive)],
                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
            )
            self.assertEqual(contract.returncode, 0, contract.stdout + contract.stderr)

            extracted = work / 'extracted'
            with tarfile.open(archive, 'r:gz') as package:
                roots = {PurePosixPath(member.name).parts[0] for member in package.getmembers() if member.name}
                self.assertEqual(len(roots), 1)
                root = roots.pop()
                for member in package.getmembers():
                    parts = PurePosixPath(member.name).parts
                    self.assertNotIn('..', parts)
                    if not member.isfile():
                        continue
                    target = extracted.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(package.extractfile(member).read())
            self.assertTrue((extracted / root).is_dir(), (root, list(extracted.rglob('*'))))
            result = subprocess.run(
                [sys.executable, 'scripts/check_docs.py'], cwd=extracted / root,
                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('docs: OK', result.stdout)


if __name__ == '__main__':
    unittest.main()
