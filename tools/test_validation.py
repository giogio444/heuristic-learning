"""Reproducibility guards must remain active in optimized Python."""
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

TOOLS = Path(__file__).resolve().parent


class ValidationTests(unittest.TestCase):
    def run_optimized(self, source):
        return subprocess.run(
            [sys.executable, '-B', '-O', '-c', textwrap.dedent(source)],
            cwd=TOOLS, capture_output=True, text=True,
        )

    def expect_error(self, source, error):
        result = self.run_optimized(source)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(error, result.stderr)

    def test_correct_compact_measures_under_optimization(self):
        result = self.run_optimized('''
            from pathlib import Path
            import tempfile
            import measure
            with tempfile.TemporaryDirectory() as tmp:
                measure.OUT = Path(tmp)
                file = measure.OUT / 'sample.py'
                file.write_bytes(b'x=1\\n')
                print(measure.compare('sample.py', ([file], 'x=1\\n')))
        ''')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), '[1, 4, 1, 4]')

    def test_mismatched_frozen_bytes_rejected(self):
        self.expect_error('''
            from pathlib import Path
            import tempfile
            import measure
            with tempfile.TemporaryDirectory() as tmp:
                measure.OUT = Path(tmp)
                file = measure.OUT / 'sample.py'
                file.write_bytes(b'x=1\\n# stale\\n')
                measure.compare('sample.py', ([file], 'x=1\\n'))
        ''', 'frozen compact bytes differ')

    def test_all_drift_reported_without_writes_or_partial_metrics(self):
        result = self.run_optimized('''
            from pathlib import Path
            import tempfile
            import compact, measure
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                compact.ROOT = root
                measure.OUT = root / 'compact'
                measure.OUT.mkdir()
                folder = root / 'sample'
                folder.mkdir()
                measure.PY = {name: ('sample', name) for name in 'abcd'}
                measure.CPP = {}
                for name in 'abcd':
                    (folder / (name + '.py')).write_bytes(b'x=1\\n')
                (measure.OUT / 'a.py').write_bytes(b'x=9\\n')
                (measure.OUT / 'b.py').write_bytes(b'x=1')
                (measure.OUT / 'c.py').write_bytes(b'x=1\\n#more\\n')
                def snapshot():
                    return {str(p.relative_to(root)):p.read_bytes()
                            for p in root.rglob('*') if p.is_file()}
                before = snapshot()
                try:
                    measure.main()
                finally:
                    if before != snapshot():
                        raise RuntimeError('verification modified fixture')
        ''')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertFalse(result.stdout)
        self.assertIn('a.py: frozen compact bytes differ', result.stderr)
        self.assertIn('first different byte at offset 2 (expected 0x31, actual 0x39)', result.stderr)
        self.assertIn('b.py: frozen compact bytes differ', result.stderr)
        self.assertIn('missing tail at byte offset 3 (1 bytes missing)', result.stderr)
        self.assertIn('c.py: frozen compact bytes differ', result.stderr)
        self.assertIn('extra tail at byte offset 4 (6 extra bytes)', result.stderr)
        self.assertIn('d.py: missing frozen compact file', result.stderr)
        self.assertNotIn('verification modified fixture', result.stderr)

    def test_aliased_local_import_rejected(self):
        self.expect_error('''
            import ast
            from compact import Strip
            Strip({'local'}).visit(ast.parse('from local import x as y'))
        ''', 'Cannot remove aliased local import')

    def test_duplicate_definition_rejected(self):
        self.expect_error('''
            from pathlib import Path
            import tempfile
            import compact
            with tempfile.TemporaryDirectory() as tmp:
                compact.ROOT = Path(tmp)
                folder = compact.ROOT / 'sample'
                folder.mkdir()
                (folder / 'a.py').write_bytes(b'def foo(): return 1\\n')
                (folder / 'b.py').write_bytes(b'def foo(): return 2\\n')
                compact.python_bundle('sample', 'a b')
        ''', 'Duplicate definition: foo')

    def test_invalid_python_roundtrip_rejected(self):
        # ast.unparse emits `1 .bit_length()`; the dense tokenizer would remove
        # the necessary space. Until support is added, reject rather than emit.
        self.expect_error('''
            import ast
            from compact import dense_python
            dense_python(ast.parse('x=(1).bit_length()'))
        ''', 'SyntaxError')

    def test_cpp_token_roundtrip_rejected(self):
        # This macro expands to `1 + + 2`. Merging tokens into `1e+2` changes it.
        self.expect_error('''
            from pathlib import Path
            import tempfile
            import compact
            with tempfile.TemporaryDirectory() as tmp:
                compact.ROOT = Path(tmp)
                folder = compact.ROOT / 'planning'
                folder.mkdir()
                (folder / 'sample.cpp').write_bytes(b'#define e +\\ndouble f() { return 1 e + 2; }\\n')
                compact.cpp_bundle('sample.cpp')
        ''', 'C++ token round trip failed')


if __name__ == '__main__':
    unittest.main()
