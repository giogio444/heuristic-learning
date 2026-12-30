"""Compare bytes and effective physical lines for paired callable source sets."""
import ast
import json
import io
import tokenize
import re
from compact import PY, CPP, OUT, cpp_bundle, python_bundle


def count(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        docs = set()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                docs.update(range(node.lineno, node.end_lineno + 1))
        lines = set()
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type != tokenize.COMMENT and tok.string.strip():
                lines.update(range(tok.start[0], tok.end[0] + 1))
        return len(lines - docs)
    text = re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',
                  lambda m: "\n" * m[0].count("\n") if m[0].startswith("/") else m[0], text, flags=re.S)
    return sum(bool(line.strip()) for line in text.splitlines())


def compare(name, pair):
    paths, text = pair
    compact = OUT / name
    assert compact.read_bytes() == text.encode("utf-8"), name
    return [sum(map(count, paths)), sum(p.stat().st_size for p in paths),
            count(compact), compact.stat().st_size]


if __name__ == "__main__":
    rows = {name+".py": compare(name+".py", python_bundle(*spec)) for name, spec in PY.items()}
    rows.update({name+".cpp": compare(name+".cpp", cpp_bundle(main)) for name, main in CPP.items()})
    print(json.dumps(rows, indent=2))
