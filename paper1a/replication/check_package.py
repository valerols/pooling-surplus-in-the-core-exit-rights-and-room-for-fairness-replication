"""check_package.py: the checks of the replication package of Paper 1A (README, Section 8).

Run from anywhere:  python paper1a/replication/check_package.py [--list]
                    python paper1a/replication/check_package.py --manifest   (in the package: every file against
                                                                              MANIFEST.sha256)
Exit status 0 only when no check fails. T14 compares the printed numbers given beside the LaTeX labels with the
version of the paper that package.toml names. T1, T5, T6, T7 and T10 read the text of the paper and are skipped, with a
line that says so, in the exported package. T15 runs tools/check_retired_terms.py: it fails on every use of a word the
author has retired (tools/retired_terms.toml) outside the places that register allows; the register is not exported,
so in the package T15 is skipped with a line, and tools/export_package.py runs the same scan on the exported tree
(refusal R8). Warnings are printed and do not fail (they are listed for a human).
Deterministic, writes nothing.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pkgtools as P  # noqa: E402
import make_trace as MT  # noqa: E402

FAIL, WARN = [], []


def fail(check, msg):
    FAIL.append((check, msg))


def warn(check, msg):
    WARN.append((check, msg))


def t14(repo: bool):
    """T14: the printed numbers ("Figure 9") that the package gives beside the LaTeX labels are those of the version
    of the working paper named in package.toml, in the trace tables and in the README; in the repository they must
    also be those of the last build (the labels files written by build_record.py)."""
    import csv
    ver = P.package()["working_paper_version"]
    arch = P.REPL / "trace-archive" / ver / "printed.csv"
    if not arch.exists():
        fail("T14", f"package.toml names the version {ver}, and trace-archive/{ver}/printed.csv does not exist: run "
                    f"paper1a/replication/make_trace.py --version {ver}")
        return
    text = arch.read_text(encoding="utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    if not rows or list(rows[0]) != MT.PRINTED_HEADER:
        fail("T14", f"trace-archive/{ver}/printed.csv is not in the format of make_trace.py (columns "
                    f"{', '.join(MT.PRINTED_HEADER)})")
        return
    num = {r["label"]: r for r in rows}
    if repo:
        now = MT.printed_csv()
        if now != text:
            new = {r["label"]: r for r in csv.DictReader(now.splitlines())}
            diff = sorted(l for l in set(num) | set(new) if num.get(l) != new.get(l))
            fail("T14", f"the last build numbers {len(diff)} labels otherwise than version {ver} of trace-archive "
                        f"(first: {diff[0]}). If the paper was renumbered, write a new version folder with "
                        f"make_trace.py --version NAME and name it in package.toml")
    ft = list(csv.DictReader((P.REPL / "trace" / "figures-tables.csv").read_text(encoding="utf-8").splitlines()))
    for r in ft:
        a = num.get(r["label"])
        if a is None:
            fail("T14", f"trace/figures-tables.csv: {r['label']} is not in trace-archive/{ver}/printed.csv")
            continue
        for k in ("printed_as", "printed_in", "page", "in_journal_version", "title"):
            if r[k] != a[k]:
                fail("T14", f"trace/figures-tables.csv: {r['label']} has {k} '{r[k]}', version {ver} has '{a[k]}'")
    for r in csv.DictReader((P.REPL / "trace" / "items.csv").read_text(encoding="utf-8").splitlines()):
        for m in re.finditer(r"([A-Z][a-z]+ [A-Z]*\d+) \(([^)]+)\)", r["figures_and_tables"]):
            a = num.get(m.group(2))
            if a is None or a["printed_as"] != m.group(1):
                fail("T14", f"trace/items.csv: item {r['item']} gives {m.group(1)} for {m.group(2)}, version {ver} "
                            f"has {a['printed_as'] if a else 'no such label'}")
    readme = (P.REPL / "README.md").read_text(encoding="utf-8")
    for r in ft:
        a = num.get(r["label"])
        if a is None:
            continue
        want = a["printed_as"] + ("" if a["in_journal_version"] == a["printed_as"]
                                  else " (journal version: %s)" % a["in_journal_version"])
        m = re.search(r"^\| ([^|]*?), page [^|]*?\(`%s`, item `" % re.escape(r["label"]), readme, re.M)
        if m is None:
            fail("T14", f"README.md: the table of Section 7 has no row for {r['label']}")
        elif m.group(1) != want:
            fail("T14", f"README.md: Section 7 prints {r['label']} as '{m.group(1)}', version {ver} has '{want}'")


def check_manifest() -> int:
    """--manifest: every file listed in MANIFEST.sha256 (the exported package) exists with its SHA-256 and size."""
    mf = P.ROOT / "MANIFEST.sha256"
    if not mf.exists():
        print("check_package --manifest: MANIFEST.sha256 is not here; it is written by the export, so this check runs "
              "in the package, not in the author's repository")
        return 1
    n, bad = 0, []
    for line in mf.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, size, path = line.split(None, 2)
        n += 1
        f = P.ROOT / path
        if not f.is_file():
            bad.append(f"missing: {path}")
        elif f.stat().st_size != int(size) or P.sha256(f) != digest:
            bad.append(f"differs: {path}")
    for b in bad:
        print(b)
    print(f"check_package --manifest: {n} files checked, {len(bad)} missing or different")
    return 1 if bad else 0


def main():
    if "--manifest" in sys.argv:
        sys.exit(check_manifest())
    man = P.manifest()
    rules = P.load_toml("file-classes.toml")["rule"]
    files = P.tracked()
    allf = set(files)
    repo = P.in_repository()
    done = []

    gen_item = {}
    for it in man["item"]:
        for g in it["generated"]:
            if g in gen_item:
                fail("T1", f"{g} is written by two items, {gen_item[g]['id']} and {it['id']}")
            gen_item[g] = it
    cited = {c["file"]: c for c in man.get("cited", [])}
    ids = [i["id"] for i in man["item"]] + [c["id"] for c in man.get("cited", [])]
    if len(ids) != len(set(ids)):
        fail("T1", "an item id is used twice")

    for it in man["item"]:
        for p in [it["script"], *it["generated"], *it["records"], *it["reads"], *it.get("also_writes", [])]:
            q = P.ROOT / p
            if not q.exists():
                fail("T3", f"{it['id']}: {p} does not exist")
            elif repo and not p.endswith("/") and p not in allf:
                fail("T3", f"{it['id']}: {p} is not tracked by git")
    done.append("T3")

    for g, it in gen_item.items():
        h = P.header_script(P.ROOT / g)
        if h is None:
            warn("T4", f"{g} names no script in its first lines (manifest: {it['script']})")
        elif Path(h).name != Path(it["script"]).name:
            fail("T4", f"{g} says it is written by {h}, the manifest says {it['script']}")
    done.append("T4")

    owner = {}
    for g in list(gen_item) + list(cited):
        for name in P.macro_defs(P.ROOT / g):
            if name in owner:
                fail("T2", f"\\{name} is defined in {owner[name]} and in {g}")
            owner[name] = g
    done.append("T2")

    for f in files:
        k, _ = P.file_class(f, rules)
        if k is None:
            fail("T8", f"{f} has no class in file-classes.toml")
    for it in man["item"]:
        if P.file_class(it["script"], rules)[0] not in P.EXPORTED_CLASSES:
            fail("T8", f"{it['id']}: its script {it['script']} is in a class that is not exported")
    done.append("T8")

    how = {e["path"]: e for e in P.load_toml("records.toml")["record"]}
    written = {"/".join(r.split("/")[:3]) for it in man["item"] for r in it["records"]}
    need = set()
    for it in man["item"]:
        for r in it["reads"]:
            top = "/".join(r.rstrip("/").split("/")[:3])
            if top not in written and top.startswith("paper1a/results/"):
                need.add(top + ("/" if (P.ROOT / top).is_dir() else ""))
    for r in sorted(need - set(how)):
        fail("T13", f"{r} is read by an item and records.toml does not say how it was computed")
    for r, e in how.items():
        for s_ in e["scripts"]:
            if not (P.ROOT / s_).exists():
                fail("T13", f"{r}: the script {s_} of records.toml does not exist")
        if e["source"] != "not recorded" and not e["commands"]:
            fail("T13", f"{r}: no command, and the source is not 'not recorded'")
    done.append("T13 (%d records)" % len(how))

    t14(repo)
    done.append("T14")

    if repo:
        out, info = MT.build()
        stale = [P.rel(p) for p, t in out.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        for s in stale:
            fail("T11", f"{s} is not current: run paper1a/replication/make_trace.py")
        import build_record
        stamp = (P.REPL / "README.pdf.source-sha256").read_text().strip() if (P.REPL / "README.pdf.source-sha256").exists() else ""
        if stamp != build_record.source_hash():
            fail("T11", "README.pdf is not current (README.md, Part II or the paper's labels changed): run "
                        "paper1a/replication/build_record.py")
        pstamp = (P.REPL / "README.public.pdf.source-sha256")
        if (pstamp.read_text().strip() if pstamp.exists() else "") != build_record.public_hash():
            fail("T11", "README.public.pdf (the README.pdf of the published copy) is not current: run "
                        "paper1a/replication/build_record.py --scratch DIR --public")
        done.append("T11")

        read = info["read"]
        read_te = P.files_read("fairness-limits-te.tex")
        read_wp = P.files_read()
        skip = {"paper1a/theory/" + m for m in P.MASTERS}
        if set(read_wp) - skip != set(read_te) - skip:
            fail("T1", "the two masters do not read the same files: %s" %
                 sorted((set(read_wp) ^ set(read_te)) - skip))
        for f in read:
            if P.header_script(P.ROOT / f) and f not in gen_item and f not in cited and not Path(f).name.startswith(
                    ("shared-", "package-")) and (
                    f.endswith("-data.tex") or "/generated/" in f or Path(f).name == "scan-table.tex"):
                fail("T1", f"{f} is a generated file that the paper reads and no item writes")
        for g in list(gen_item) + list(cited):
            if g not in read:
                fail("T1", f"{g} is in the manifest and the paper does not read it")
        done.append("T1")

        fl = P.floats(info["lines"])
        labs = [f["label"] for f in fl]
        for f in fl:
            if f["label"] is None and f["caption"]:
                fail("T5", f"a {f['env']} with a caption and no fig: or tab: label at {f['file']}:{f['line']}")
            elif f["label"] is None:
                warn("T5", f"a {f['env']} without caption or label at {f['file']}:{f['line']} (not a numbered float)")
        for l in set(labs):
            if l and labs.count(l) > 1:
                fail("T5", f"label {l} is used by {labs.count(l)} floats")
        done.append("T5")

        text = "\n".join(t for _, _, t in info["lines"])
        resolve = info["resolve"]
        seen = {}
        for f, i, t in info["lines"]:
            for a in re.findall(r"\\fname\{((?:[^{}]|\{[^{}]*\})*)\}", t):
                for tok in MT.fname_tokens(a):
                    seen.setdefault(tok, f"{f.replace('paper1a/theory/', '')}:{i}")
        n_ok = 0
        for tok, at in sorted(seen.items()):
            st, cands = resolve(tok)
            if st == "unresolved":
                fail("T6", f"{tok} (first at {at}) is not a file or folder of the package")
            elif st == "ambiguous":
                warn("T6", f"{tok} (first at {at}) names {len(cands)} files: {', '.join(cands[:4])}")
            else:
                n_ok += 1
        done.append("T6 (%d names resolve)" % n_ok)

        cdata = (Path(__file__).resolve().parents[1] / "theory" / "c-data.tex").read_text(encoding="utf-8", errors="replace")
        part2 = set(re.findall(r"\\newlabel\{([^}]+)\}", (Path(__file__).resolve().parents[1] / "cited" /
                                                              "readme-labels.tex").read_text(encoding="utf-8")))
        for f in info["fitems"]:
            if f["label"] in part2:
                cap = next(x["caption"] for x in fl if x["label"] == f["label"])
                if "\\emph{Source" not in cap:
                    fail("T7", f"{f['label']}: the caption has no Source sentence")
                elif "\\pkgsource{%s}" % f["id"] not in cap and f["label"] not in man.get("pointer_in_sources", []):
                    fail("T7", f"{f['label']}: the caption's Source sentence does not end with \\pkgsource{{{f['id']}}}")
            elif "\\ref{%s}" % f["label"] not in cdata:
                fail("T7", f"{f['label']}: no entry in Part II (c-data.tex) for this float")
        for m in re.finditer(r"\\(?:pkgsource|rp)\{([^}]+)\}", text):
            if m.group(1) not in set(ids) | {x["id"] for x in info["fitems"]}:
                fail("T7", f"the paper points to the item {m.group(1)}, which does not exist")
        done.append("T7")

        code_seeds = set()
        for f in files:
            if f.endswith(".py") and P.file_class(f, rules)[0] in P.EXPORTED_CLASSES:
                code_seeds |= set(re.findall(r"\b(2026\d{4})\b", (P.ROOT / f).read_text(encoding="utf-8",
                                                                                         errors="replace")))
        printed = {}
        for f, i, t in info["lines"]:
            for m in re.finditer(r"seeds?[^.]{0,60}?\b(2026\d{4})\b", t):
                printed.setdefault(m.group(1), f"{f.replace('paper1a/theory/', '')}:{i}")
        for s, at in sorted(printed.items()):
            if s not in code_seeds:
                fail("T10", f"seed {s} printed at {at} is in no script of the package")
        done.append("T10 (%d seeds printed)" % len(printed))

        sys.path.insert(0, str(P.ROOT / "tools"))
        import check_retired_terms as RT
        hits = RT.scan(P.ROOT)
        for pat, f, i, txt in hits:
            fail("T15", f"{f}:{i}: a retired word ({pat}), see tools/retired_terms.toml: {txt[:100]}")
        done.append("T15 (%d uses of retired words)" % len(hits))
    else:
        print("T1, T5, T6, T7, T10, T11, T15: skipped, the text of the paper and the register of retired words are not "
              "in the exported package (the export ran the scan of retired words, refusal R8)")

    for c, m in WARN:
        print(f"warning {c}: {m}")
    for c, m in FAIL:
        print(f"FAIL {c}: {m}")
    print("check_package: ran %s; %d failures, %d warnings" % (", ".join(done), len(FAIL), len(WARN)))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
