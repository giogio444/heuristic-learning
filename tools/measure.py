"""Compare bytes and effective physical lines for paired callable source sets."""
import ast
import json
import io
import tokenize
import re
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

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
    expected = text.encode("utf-8")
    try:
        actual = compact.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("missing frozen compact file") from exc
    if actual != expected:
        offset = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
                      min(len(expected), len(actual)))
        if offset == len(actual):
            detail = f"missing tail at byte offset {offset} ({len(expected)-len(actual)} bytes missing)"
        elif offset == len(expected):
            detail = f"extra tail at byte offset {offset} ({len(actual)-len(expected)} extra bytes)"
        else:
            detail = (f"first different byte at offset {offset} "
                      f"(expected 0x{expected[offset]:02x}, actual 0x{actual[offset]:02x})")
        raise ValueError(f"frozen compact bytes differ from regenerated source; {detail}")
    return [sum(map(count, paths)), sum(p.stat().st_size for p in paths),
            count(compact), len(actual)]


def main():
    cases = [(name+".py", python_bundle, spec) for name, spec in PY.items()]
    cases += [(name+".cpp", cpp_bundle, (source,)) for name, source in CPP.items()]
    rows, errors = {}, []
    for name, bundle, args in cases:
        try:
            rows[name] = compare(name, bundle(*args))
        except (ValueError, SyntaxError, FileNotFoundError) as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        print("Compact verification failed (zero-based byte offsets):", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
