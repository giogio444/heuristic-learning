"""Assemble the reviewed, task-specific single-file editions with Python 3.12."""
import ast
from collections import Counter
from io import StringIO
from pathlib import Path
import re
import string
import tokenize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "compact"
PY = {
    "pivot_lite": ("pivot", "PivotLite"),
    "gap_return": ("tracking/box_online", "adaptive_segment gap_return"),
    "box_offline": ("tracking/box_offline", "adaptive_segment departure box_offline"),
    "centerline": ("tracking/appearance_online", "centerline"),
    "appearance_offline": ("tracking/appearance_offline", "centerline weave two_pass crosscheck offline"),
    "hz604": ("camera/hz604", "tracks geometry bundle exposure features patch stitch reconstruct sparse"),
}
CPP = {
    "panda": "panda/timed.cpp",
    "baxter": "baxter/cpu.cpp",
    "load": "load/query.cpp",
    "pace": "load/pace.cpp",
}


class Strip(ast.NodeTransformer):
    """Remove only documentation and imports supplied by the same file."""
    def __init__(self, local):
        self.local = local

    def visit_ImportFrom(self, node):
        if node.module in self.local:
            if any(a.asname for a in node.names):
                raise ValueError(f"Cannot remove aliased local import from {node.module}")
            return None
        return node

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return node


def shorten(fn):
    # Consistent renaming within a complete function. Do not change keyword
    # arguments, signatures, attributes, imported names or global references.
    nodes = list(ast.walk(fn))
    if any(isinstance(n, (ast.Global, ast.Nonlocal, ast.ClassDef)) for n in nodes):
        return
    names = [n for n in nodes if isinstance(n, ast.Name)]
    assigned = {n.id for n in names if isinstance(n.ctx, ast.Store)}
    reserved = {n.arg for n in nodes if isinstance(n, ast.arg)}
    reserved |= {n.name for n in nodes if isinstance(n, (ast.ExceptHandler, ast.FunctionDef))}
    reserved |= {n.asname or n.name for n in nodes if isinstance(n, ast.alias)}
    # Bind only names that are genuine function locals at the outer level.
    code = compile(ast.Module([fn], []), "<compact>", "exec")
    co = next(c for c in code.co_consts if hasattr(c, "co_varnames"))
    chosen = (assigned & set(co.co_varnames + co.co_cellvars)) - reserved
    count = Counter(n.id for n in names if n.id in chosen and len(n.id) > 1)
    free = iter(c for c in string.ascii_letters if c not in reserved | {n.id for n in names})
    order = sorted(count, key=lambda s: -(len(s)-1) * count[s])
    mapping = dict(zip(order, free))
    for n in names:
        n.id = mapping.get(n.id, n.id)


def dense_python(tree):
    # Use syntax-tree round trips instead of relying on regexes for literals.
    source = ast.unparse(tree)
    lines = []
    for line in source.splitlines():
        if not line.strip():
            continue
        body = line.lstrip()
        out = []
        prior = ""
        for tok in tokenize.generate_tokens(StringIO(body).readline):
            if not tok.string or tok.type in (tokenize.ENDMARKER, tokenize.NEWLINE):
                continue
            s = tok.string
            if prior and (prior[-1].isalnum() or prior[-1] in "_'\"") and (s[0].isalnum() or s[0] in "_'\""):
                out.append(" ")
            out.append(s)
            prior = s
        short = body if any(x in body for x in ("f'", 'f"')) else "".join(out)
        lines.append(" " * ((len(line)-len(body))//4) + short)
    text = "\n".join(lines) + "\n"
    if ast.dump(ast.parse(text)) != ast.dump(tree):
        raise ValueError("Compacted Python changed its AST")
    return text


def python_bundle(folder, modules):
    paths = [ROOT / folder / (module + ".py") for module in modules.split()]
    body, seen, definitions = [], set(), set()
    for path in paths:
        source = ast.parse(path.read_bytes())
        for node in Strip(set(modules.split())).visit(source).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                sig = ast.dump(node)
                if sig in seen:
                    continue
                seen.add(sig)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                # Only offline.track is used by the final r168 interface.
                if node.name == "track" and path.stem in ("weave", "two_pass"):
                    continue
                if node.name in definitions:
                    raise ValueError(f"Duplicate definition: {node.name}")
                definitions.add(node.name)
                if isinstance(node, ast.FunctionDef):
                    shorten(node)
                else:
                    for method in node.body:
                        if isinstance(method, ast.FunctionDef):
                            shorten(method)
            body.append(node)
    tree = ast.Module(body, [])
    text = dense_python(tree)
    return paths, text


# The four fixed source sets use ordinary literals, no raw string or block macros.
TOKEN = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*.*?\*/|[a-zA-Z_]\w*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[fulFUL]*|::|->|\+\+|--|&&|\|\||[<>=+*/!\-]=|<<|>>|[^\s]''', re.S)


def cpp_bundle(main):
    paths = []

    def inline(path):
        paths.append(path)
        text = path.read_text(encoding="utf-8")
        if path.name in ("timed.cpp", "cpu.cpp"):
            text = re.sub(r"#if DIM == 14\n(.*?)#else\n(.*?)#endif", lambda m: m[1 if main.startswith("baxter/") else 2], text, flags=re.S)
        return re.sub(r'^#include "([^"]+)"', lambda m: inline(path.parent / m[1]), text, flags=re.M)

    source = inline(ROOT / "planning" / main)
    lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if stripped != "#pragma once":
                lines.append(stripped)
            continue
        tokens = [t for t in TOKEN.findall(line) if not t.startswith(("//", "/*"))]
        if not tokens:
            continue
        text = tokens[0]
        for a, b in zip(tokens, tokens[1:]):
            space = TOKEN.findall(a+b) != [a, b] or a.endswith('"') or b.startswith('"')
            text += (" " if space else "") + b
        if TOKEN.findall(text) != tokens:
            raise ValueError(f"C++ token round trip failed: {line!r} -> {text!r}")
        lines.append(text)
    return paths, "\n".join(lines) + "\n"


def write(name, paths, text):
    data = text.encode("utf-8")
    (OUT / name).write_bytes(data)
    print(name, sum(p.stat().st_size for p in paths), len(data))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, spec in PY.items():
        write(name+".py", *python_bundle(*spec))
    for name, main in CPP.items():
        write(name+".cpp", *cpp_bundle(main))
