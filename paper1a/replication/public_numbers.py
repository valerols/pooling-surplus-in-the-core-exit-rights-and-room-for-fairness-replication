"""public_numbers.py: the printed number beside every LaTeX label in the text of the published copy of the package.

A reader of the package holds the PDF of the paper, which says "Theorem 10". The scripts, the records and their notes
name the same result by its LaTeX label, Theorem 10 (thm:G). In the exported copy only, every label that stands in running text is
given the number that the PDF prints, in the form the README uses: "Theorem thm:G" and "thm:G" both become
"Theorem 10 (thm:G)", and a label of Part II of the README becomes, for example, "Figure R12 (fig:tightsim)".

The numbers are those of the version of the paper that the package traces: paper1a/replication/trace-archive/<version>/
printed.csv, for the version named in package.toml (check T14 keeps that file equal to the build of the paper).

Left as they are:
  - a label inside a LaTeX command or a name (\\ref{thm:G}, R-thm:G, r@thm:G), so that LaTeX and the files it reads
    are unchanged;
  - a label between quotes ("thm:G"), which in code and in records is an identifier, not text;
  - a label that already has its number ("Theorem 10 (thm:G)");
  - the README, the trace tables, the archive of printed numbers and the labels files, which give the numbers in
    places of their own;
  - LaTeX files, whose labels the PDF prints as numbers;
  - the files that the master script rewrites (the generated files and the records of the items), and in a script
    everything but its descriptions (the docstrings of the module, its classes and its functions): what
    a script writes must stay exactly what it writes, so that the master script reproduces its files byte for byte.

Usage: called by tools/export_package.py after public_names.py. Alone: python public_numbers.py TREE
"""
from __future__ import annotations

import csv
import re
import sys
import tomllib
from pathlib import Path

TEXT = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".yml"}
SKIP_NAMES = {"README.md", "README.in.md", "paper-labels.tex", "journal-labels.tex", "readme-labels.tex",
              "paper-citations.tex", "figures.tex", "MANIFEST.sha256"}
SKIP_DIRS = {".git", "trace", "trace-archive", "__pycache__"}

LABEL = re.compile(r"(?<![\w{\\/:@'\"\-])(?:fig|tab|thm|prop|lem|cor|rem|def|ass|sec|app|eq|conj|prog|ex):"
                   r"[A-Za-z0-9][A-Za-z0-9:_\-]*")
KIND_BEFORE = re.compile(r"(?:Theorems?|Propositions?|Lemmas?|Corollar(?:y|ies)|Remarks?|Definitions?|Assumptions?|"
                         r"Figures?|Tables?|Sections?|Appendix|Appendices|Equations?|Conjectures?|Programs?|"
                         r"Examples?)[ ~]$")
NUMBERED_BEFORE = re.compile(r"[A-Z]?\d+(?:\.\d+)* \($")


def numbers(tree: Path) -> dict:
    """{label: printed name ("Theorem 10", "Figure R12")} for the version that package.toml names."""
    pkg = tomllib.loads((tree / "paper1a" / "replication" / "package.toml").read_text(encoding="utf-8"))
    f = tree / "paper1a" / "replication" / "trace-archive" / pkg["working_paper_version"] / "printed.csv"
    return {r["label"]: r["printed_as"] for r in csv.DictReader(f.read_text(encoding="utf-8").splitlines())}


def rewrite(text: str, names: dict) -> tuple:
    out, pos, n = [], 0, 0
    for m in LABEL.finditer(text):
        lab = m.group(0)
        while lab and lab not in names and lab[-1] in ":-_":
            lab = lab[:-1]
        if lab not in names:
            continue
        end = m.start() + len(lab)
        if text[end:end + 1] in ("}", "'", '"'):
            continue
        head = text[max(0, m.start() - 24):m.start()]
        if NUMBERED_BEFORE.search(head):
            continue
        kind, number = names[lab].rsplit(" ", 1)
        part = re.match(r"\([a-z]{1,4}\)", text[end:])
        if part:
            number, lab, end = number + part.group(0), lab + part.group(0), end + len(part.group(0))
        out.append(text[pos:m.start()])
        if KIND_BEFORE.search(head):
            out.append("%s (%s)" % (number, lab))
        else:
            out.append("%s %s (%s)" % (kind, number, lab))
        pos, n = end, n + 1
    out.append(text[pos:])
    return "".join(out), n


def rewrite_python(src: str, names: dict) -> tuple:
    """Numbers in the docstrings of a script only: its code and the strings it writes are not touched."""
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src, 0
    lines = src.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            d = node.body[0]
            if isinstance(d, ast.Expr) and isinstance(d.value, ast.Constant) and isinstance(d.value.value, str):
                def off(lineno, col):
                    return starts[lineno - 1] + len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8"))
                spans.append((off(d.lineno, d.col_offset), off(d.end_lineno, d.end_col_offset)))
    out, pos, n = [], 0, 0
    for a, b in sorted(spans):
        t, k = rewrite(src[a:b], names)
        out += [src[pos:a], t]
        pos, n = b, n + k
    out.append(src[pos:])
    return "".join(out), n


def written_by_items(tree: Path) -> set:
    """The files that the master script rewrites: generated files and records of the items, which must stay as the
    scripts write them."""
    man = tomllib.loads((tree / "paper1a" / "replication" / "manifest.toml").read_text(encoding="utf-8"))
    out = set()
    for it in man["item"]:
        out |= set(it["generated"]) | set(it["records"]) | set(it.get("also_writes", []))
    return out


def apply(tree: Path) -> dict:
    names = numbers(tree)
    keep = written_by_items(tree)
    files = labels = 0
    for p in sorted(tree.rglob("*")):
        rel = p.relative_to(tree)
        if not p.is_file() or set(rel.parts) & SKIP_DIRS or p.name in SKIP_NAMES or p.suffix not in TEXT:
            continue
        if rel.as_posix() in keep or any(rel.as_posix().startswith(k) for k in keep if k.endswith("/")):
            continue
        try:
            s = p.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        t, n = rewrite_python(s, names) if p.suffix == ".py" else rewrite(s, names)
        if n:
            p.write_bytes(t.encode("utf-8"))
            files, labels = files + 1, labels + n
    return dict(files=files, labels=labels)


if __name__ == "__main__":
    st = apply(Path(sys.argv[1]))
    print("public numbers: %d labels given their printed number in %d files" % (st["labels"], st["files"]))
