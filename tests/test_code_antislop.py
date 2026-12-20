import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import code_antislop


FIXTURES = Path(__file__).parent / "fixtures" / "antislop"


class CodeAntislopTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(code_antislop.DEFAULT_CONFIG.read_text())

    def check(self, source, config=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "sample.py")
            path.write_text(source, encoding="utf-8")
            return code_antislop.check_file(path, config or self.config, "sample.py")

    def test_each_rule_has_a_positive_fixture(self):
        for rule in self.config["rules"]:
            with self.subTest(rule=rule):
                source = (FIXTURES / (rule + ".py.txt")).read_text()
                findings = self.check(source)
                self.assertIn(rule, [f["rule"] for f in findings])
                self.assertTrue(all(f["file"] == "sample.py" and f["line"] >= 1 for f in findings))

    def test_clean_fixtures(self):
        for path in FIXTURES.glob("clean-*.py.txt"):
            with self.subTest(fixture=path.name):
                self.assertEqual(self.check(path.read_text()), [])

    def test_returning_and_docstring_stubs(self):
        for source in ("def hook():\n    return None\n", 'def hook():\n    """Not implemented."""\n', 'def hook():\n    return "not implemented"\n', 'def hook():\n    raise RuntimeError("not implemented")\n', 'def hook():\n    raise NotImplementedError\n'):
            with self.subTest(source=source):
                self.assertIn("stub-body", [f["rule"] for f in self.check(source)])

    def test_literal_return_is_not_automatically_a_stub(self):
        self.assertEqual(self.check("def answer():\n    return 42\n"), [])

    def test_docstring_action_marker(self):
        findings = self.check('"""TODO: extend coverage."""\n')
        self.assertEqual([f["rule"] for f in findings], ["placeholder-marker"])

    def test_generic_errors_in_response_fields(self):
        for source in ('response = {"error": "failed"}\n', 'respond(detail="error")\n'):
            with self.subTest(source=source):
                self.assertIn("generic-error", [f["rule"] for f in self.check(source)])

    def test_unreachable_branch(self):
        findings = self.check('if False:\n    print("unreachable")\n')
        self.assertEqual([(f["line"], f["rule"]) for f in findings], [(2, "dead-code")])

    def test_comment_restatement_and_string_boundaries(self):
        self.assertIn("obvious-comment", [f["rule"] for f in self.check("count = 1\n# Increment count\ncount += 1\n")])
        self.assertEqual(self.check('text = "# TODO: not a comment"\n'), [])

    def test_inline_ignore_is_rule_scoped_and_not_a_string(self):
        self.assertEqual(self.check("# Step 1: count  # antislop: ignore[numbered-step] fixture\ncount = 2\n"), [])
        findings = self.check("# Step 1: count  # antislop: ignore[hedging-comment] fixture\ncount = 2\n")
        self.assertIn("numbered-step", [f["rule"] for f in findings])
        findings = self.check('api_key = "antislop: ignore fake-fixture-credential"\n')
        self.assertIn("hardcoded-secret", [f["rule"] for f in findings])

    def test_secrets_are_redacted_in_both_output_modes(self):
        fake = "fake-fixture-credential-only"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "sample.py")
            path.write_text('api_key = ' + repr(fake) + '\n')
            for options in ([], ["--json"]):
                with self.subTest(options=options):
                    result = subprocess.run([sys.executable, str(Path(code_antislop.__file__)), str(path), *options], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1)
                    self.assertNotIn(fake, result.stdout + result.stderr)
                    self.assertIn("credential-literal", result.stdout)
                    if options:
                        self.assertEqual(json.loads(result.stdout)[0]["line"], 1)

    def test_secret_kinds_without_sensitive_variable_names(self):
        fake_values = {
            "provider-token": "sk-" + "fake" * 8,
            "aws-access-key": "AKIA" + "A" * 16,
            "private-key": "-----BEGIN PRIVATE KEY-----",  # antislop: ignore[hardcoded-secret] synthetic key header for detection test
            "jwt": "eyJmYWtl.eyJmYWtl." + "fake" * 4,
        }
        for kind, fake in fake_values.items():
            with self.subTest(kind=kind):
                findings = self.check("value = " + repr(fake) + "\n")
                self.assertIn(kind, [f.get("kind") for f in findings])
                self.assertNotIn(fake, json.dumps(findings))

    def test_configuration_controls_patterns_and_severity(self):
        config = copy.deepcopy(self.config)
        config["comment_rules"]["hedging-comment"] = "uncertain phrase"
        config["rules"]["hedging-comment"]["severity"] = "error"
        findings = self.check("# uncertain phrase\n", config)
        self.assertEqual(findings[0]["severity"], "error")
        self.assertEqual(self.check("# should work\n", config), [])
        config["rules"]["hedging-comment"]["severity"] = "off"
        self.assertEqual(self.check("# uncertain phrase\n", config), [])

    def test_excluded_files_and_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("vendor", "generated", "state"):
                (root / name).mkdir()
                (root / name / "sample.py").write_text("def hook():\n    pass\n")
            config = copy.deepcopy(self.config)
            config["exclude"].append("generated")
            self.assertEqual(code_antislop.scan(root, config), [])

    def test_warning_only_and_clean_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "sample.py")
            for source in ("# should work\n", "count = 2\n"):
                path.write_text(source)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(code_antislop.main([str(path)]), 0)

    def test_missing_path_fails_instead_of_reporting_clean(self):
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    code_antislop.main([str(Path(folder, "missing"))])
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
