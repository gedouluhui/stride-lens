from pathlib import Path
import unittest

from scripts.check_docs import check_install_contract

ROOT = Path(__file__).resolve().parents[1]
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


if __name__ == '__main__':
    unittest.main()
