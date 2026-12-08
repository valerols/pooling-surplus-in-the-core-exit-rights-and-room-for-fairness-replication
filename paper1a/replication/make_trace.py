"""make_trace.py: everything the replication package of Paper 1A generates from manifest.toml and the files.

Run from anywhere:  python paper1a/replication/make_trace.py [--check] [--version NAME]

It writes
  paper1a/replication/trace/numbers.csv          one row per generated macro: item, file, script, value, where printed
  paper1a/replication/trace/figures-tables.csv   one row per figure and table: its printed number and title, item,
                                                 source file, the number items it draws from, their scripts, records
                                                 and seeds, the caption's Source
  paper1a/replication/trace/records.csv          one row per record entry of paper1a/results: which items read or write
                                                 it, its documentation, the commands recorded in it by the runs
  paper1a/replication/trace/items.csv            one row per item of the manifest
  paper1a/theory/package-data.tex                the macros of the paper that name the package and its items
  paper1a/replication/figures.tex                a driver that compiles every figure and table alone
  paper1a/replication/README.md                  from README.in.md, with the generated tables filled in
Printed numbers ("Figure 9", "Table R4") are read from the labels files that build_record.py writes from the last
build (pkgtools.LABEL_FILES). With --version NAME it also writes paper1a/replication/trace-archive/NAME/printed.csv:
the printed number, page and title of every figure, table, section and labelled statement of the working paper and
of Part II of the README, with the number in the journal version beside it. One such folder is written for each
posted version of the paper and never edited afterwards. The tables of the README print the numbers of the version
that package.toml names (working_paper_version), and check_package.py (T14) fails when they are not those of the
last build.

With --check nothing is written: the script exits 1 if a file it would write differs from the one on disk.
In the exported package the sections of the paper are absent; the script then says so and stops, because the trace
is exported ready-made.

Deterministic: no seed, no time stamp, no dependence on git.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pkgtools as P  # noqa: E402

TRACE = P.REPL / "trace"
NOT_PRINTED = dict(kind="", number="??", document="", page="", journal_number="??", journal_page="", title="")
PATH_EXT = (".py", ".json", ".jsonl", ".tex", ".txt", ".csv", ".md", ".gz", ".npz", ".png", ".toml", ".sty")


def csv_text(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def fname_tokens(arg: str) -> list:
    """The file and folder names inside one \\fname{...}: tokens with a known extension or a trailing slash."""
    s = (arg.replace("\\_", "_").replace("-{}", "-").replace("{}", "").replace("\\allowbreak", "")
         .replace("\\-", "").replace("{,}", ",").replace("\\slash", "/").replace("\\", "/"))
    out = []
    for tok in re.split(r",\s+|\s+and\s+|\s+", s):
        tok = tok.strip().strip(",.;:()")
        if tok and (tok.endswith(PATH_EXT) or tok.endswith("/")) and "$" not in tok:
            out.append(tok)
    return out


SEARCH = ("", "paper1a/", "paper1a/code/", "paper1a/results/", "paper1a/theory/", "paper1a/code/checks/",
          "paper1a/code/sims/")


def resolver(files):
    allf = set(files)
    dirs, base = set(), {}
    for f in files:
        parts = f.split("/")
        for i in range(1, len(parts)):
            dirs.add("/".join(parts[:i]))
        base.setdefault(parts[-1], []).append(f)

    def resolve(tok):
        """(status, candidates): ok, ok-basename, pattern, ambiguous, unresolved."""
        t = tok.rstrip("/")
        if "*" in t:
            import fnmatch
            hits = [f for f in files for p in SEARCH if fnmatch.fnmatchcase(f, p + t)]
            return ("pattern" if hits else "unresolved"), sorted(set(hits))[:5]
        cands = [p + t for p in SEARCH if (p + t) in allf or (p + t) in dirs]
        if cands:
            return "ok", cands
        b = base.get(t.split("/")[-1], [])
        if "/" in t:
            b = [f for f in b if f.endswith("/" + t)]
        if len(b) == 1:
            return "ok-basename", b
        if len(b) > 1:
            return "ambiguous", b
        return "unresolved", []

    return resolve


def build():
    man = P.manifest()
    pkg = P.package()
    rules = P.load_toml("file-classes.toml")["rule"]
    lines = P.flatten_all()
    read = P.files_read_all()
    files = P.tracked()
    exported = [f for f in files if P.file_class(f, rules)[0] in P.EXPORTED_CLASSES]
    resolve = resolver(exported)
    out = {}

    gen_item = {}
    for it in man["item"]:
        for g in it["generated"]:
            gen_item[g] = it
    for c in man.get("cited", []):
        gen_item[c["file"]] = c
    macro = {}
    for g, it in gen_item.items():
        for name, val in P.macro_defs(P.ROOT / g).items():
            macro[name] = (it["id"], g, val)
    used = {}
    use_re = re.compile(r"\\([A-Za-z]+)")
    for f, i, t in lines:
        if f in gen_item and not f.endswith(("tab-covers.tex", "scan-table.tex")):
            continue
        for m in use_re.finditer(t):
            if m.group(1) in macro:
                used.setdefault(m.group(1), []).append(f"{f.replace('paper1a/theory/', '')}:{i}")
    rows = []
    for name in sorted(macro):
        iid, g, val = macro[name]
        it = gen_item[g]
        places = used.get(name, [])
        v = " ".join(val.split())
        rows.append([name, iid, g, it.get("script", "paper1a/cited/CITED.md"), v if len(v) <= 80 else v[:77] + "...",
                     len(places), "; ".join(places[:12]) + (" ..." if len(places) > 12 else "")])
    out[TRACE / "numbers.csv"] = csv_text(["macro", "item", "generated_file", "script", "value", "times_printed",
                                           "printed_at"], rows)

    fl = [f for f in P.floats(lines) if f["label"]]
    printed = {r["label"]: r for r in P.printed_rows()}
    frows, fitems = [], []
    for f in fl:
        names = sorted({m.group(1) for m in use_re.finditer(f["body"]) if m.group(1) in macro})
        items = sorted({macro[n][0] for n in names})
        its = [gen_item[macro[n][1]] for n in names]
        its = list({i["id"]: i for i in its}.values())
        scripts = sorted({i.get("script", "paper1a/cited/CITED.md") for i in its})
        seeds = sorted({s for i in its for s in i.get("seeds", []) if s != "none"})
        src = re.search(r"\\emph\{Source:?\}:?\s*(.*)", f["caption"], re.S)
        src_text = " ".join(src.group(1).split()) if src else ""
        kind = re.split(r"[,.]", src_text)[0] if src_text else ""
        typed = sorted({t for a in re.findall(r"\\fname\{((?:[^{}]|\{[^{}]*\})*)\}", f["caption"])
                        for t in fname_tokens(a)})
        fid = P.item_id_of_label(f["label"])
        pr = printed.get(f["label"], NOT_PRINTED)
        fitems.append(dict(id=fid, label=f["label"], env=f["env"], file=f["file"], number_items=items,
                           scripts=scripts, seeds=seeds, typed=typed, kind=kind, macros=len(names), printed=pr))
        frows.append([P.printed_name(pr, journal=False), pr["document"], pr["page"], P.journal_name(pr),
                      pr["title"], f["label"], fid, f["env"], f["file"], f["line"], kind, len(names),
                      "; ".join(items), "; ".join(scripts), "; ".join(seeds), "; ".join(typed)])
    out[TRACE / "figures-tables.csv"] = csv_text(
        ["printed_as", "printed_in", "page", "in_journal_version", "title", "label", "item", "environment",
         "source_file", "line", "source_kind_in_caption", "macros_used", "number_items", "scripts",
         "master_seeds_of_those_scripts", "files_named_in_caption"], frows)
    floats_of_item = {}
    for f in fitems:
        for i in f["number_items"]:
            floats_of_item.setdefault(i, []).append(f)

    irows = []
    for it in man["item"]:
        irows.append([it["id"], "; ".join("%s (%s)" % (P.printed_name(f["printed"], journal=False), f["label"])
                                          for f in floats_of_item.get(it["id"], [])),
                      it["script"], it["command"], it.get("full", it["command"]), it["tier"],
                      it["seconds"], it.get("full_seconds", it["seconds"]), "; ".join(it["generated"]),
                      "; ".join(it["records"]), "; ".join(it["reads"]), "; ".join(it["seeds"]), it["kind"]])
    out[TRACE / "items.csv"] = csv_text(["item", "figures_and_tables", "script", "quick_command", "full_command",
                                         "tier", "quick_seconds", "full_seconds", "generated", "records_written",
                                         "records_read", "seeds", "kind"], irows)

    res = sorted({"/".join(f.split("/")[:3]) for f in files if f.startswith("paper1a/results/")})
    readers, writers = {}, {}
    for it in man["item"]:
        for r in it["reads"]:
            readers.setdefault("/".join(r.rstrip("/").split("/")[:3]), set()).add(it["id"])
        for r in it["records"]:
            writers.setdefault("/".join(r.split("/")[:3]), set()).add(it["id"])
    rrows = []
    for r in res:
        p = P.ROOT / r
        inside = [f for f in files if f == r or f.startswith(r + "/")]
        docs = [n for n in ("README.md", "repro.py", "run_manifest.json", "run_log.md", "PREREGISTRATION.md")
                if (p / n).exists()] if p.is_dir() else []
        cmds = set()
        for f in inside:
            if f.endswith(".json") and (P.ROOT / f).stat().st_size < 3_000_000:
                try:
                    find_commands(json.loads((P.ROOT / f).read_text(encoding="utf-8")), cmds)
                except Exception:
                    pass
        scripts_inside = sum(1 for f in inside if f.endswith(".py"))
        rrows.append([r + ("/" if p.is_dir() else ""), len(inside), "; ".join(sorted(writers.get(r, []))),
                      "; ".join(sorted(readers.get(r, []))), "; ".join(docs), scripts_inside,
                      " || ".join(sorted(cmds))[:600]])
    out[TRACE / "records.csv"] = csv_text(["record", "files", "written_by_item", "read_by_items",
                                           "documentation_in_folder", "scripts_in_folder",
                                           "commands_recorded_by_the_runs"], rrows)

    fig_pages, seen_files = {}, set()
    for f in fl:
        if f["file"] in seen_files or not Path(f["file"]).name.startswith(("fig-", "tab-")) \
                or not (P.THEORY / Path(f["file"]).name).exists():
            continue
        seen_files.add(f["file"])
        if printed.get(f["label"], NOT_PRINTED)["document"] == "README Part II":
            break
        for g in fl:
            if g["file"] == f["file"]:
                fig_pages[g["label"]] = len(fig_pages) + 1

    T = ["% package-data.tex -- generated by paper1a/replication/make_trace.py from manifest.toml and package.toml.",
         "% Do not edit by hand. The paper names the replication package and its items only through these macros.",
         "\\newcommand{\\pkgname}{%s}" % pkg["title"],
         "\\newcommand{\\pkgurl}{%s}" % pkg["url"].replace("%", "\\%").replace("#", "\\#"),
         "\\newcommand{\\pkgdoi}{%s}" % pkg["concept_doi"],
         "% \\pkglink: the link the bibliography entry of the package prints. The DOI once Zenodo has assigned it.",
         "\\newcommand{\\pkglink}{\\url{%s}}" % (("https://doi.org/" + pkg["concept_doi"]) if pkg["concept_doi"]
                                                 else pkg["url"]),
         "\\newcommand{\\pkgrelease}{%s}" % pkg["release"],
         "\\newcommand{\\pkgpaperversion}{%s}" % pkg["working_paper_version"],
         "% \\pkgsource{id}: the pointer that ends the Source sentence of a caption. \\rp{id}: the same in running text.",
         "\\providecommand{\\pkgitem}[1]{\\texttt{#1}}",
         "\\newcommand{\\pkgsource}[1]{Package item \\pkgitem{#1}.}",
         "\\newcommand{\\rp}[1]{replication package, item \\pkgitem{#1}}",
         "% \\pkgfigpage{label}: the page of a figure or table in the PDF that replication/figures.tex compiles",
         "\\makeatletter\\newcommand{\\pkgfigpage}[1]{\\@ifundefined{pkgfp@#1}{??}{\\csname pkgfp@#1\\endcsname}}\\makeatother"]
    T += ["\\expandafter\\def\\csname pkgfp@%s\\endcsname{%d}" % (lab, pg) for lab, pg in fig_pages.items()]
    out[P.THEORY / "package-data.tex"] = "\n".join(T) + "\n"

    def tt(s):
        return "\\fname{" + P.tex_escape(s).replace("paper1a/code/", "").replace("paper1a/results/", "").replace(
            "-", "-\\allowbreak{}") + "}"

    def pid(i):
        return "\\pkgitem{%s}" % i.replace("-", "-\\allowbreak{}")

    M = ["% package-map.tex -- generated by paper1a/replication/make_trace.py from manifest.toml. Do not edit by hand.",
         "% The rows of the replication map of Appendix app:sources: one row for each figure and table, then one for",
         "% each group of printed numbers."]
    for f in fitems:
        if f["number_items"]:
            src = ", ".join(pid(i) for i in f["number_items"])
            sc = ", ".join(tt(s) if s.endswith(".py") else "copied from another paper (its entry in "
                           "Appendix~\\ref{app:figsrc})" for s in f["scripts"])
            sd = ", ".join(f["seeds"]) if f["seeds"] else "none"
        else:
            src, sc, sd = "no generated number", "drawn in LaTeX, no computation", ""
        kindword = "Figure" if f["env"] == "figure" else "Table"
        M.append("%s~\\ref{%s} & %s & %s & %s & %s \\\\" % (kindword, f["label"], pid(f["id"]), src, sc, sd))
    M.append("\\midrule")
    for it in man["item"]:
        recs = ", ".join(tt(r) for r in it["reads"][:4]) + (" and %d more" % (len(it["reads"]) - 4)
                                                             if len(it["reads"]) > 4 else "")
        M.append("%s & %s & %s & %s & %s \\\\" % (
            pid(it["id"]), ", ".join(tt(g.replace("paper1a/theory/", "")) for g in it["generated"]), tt(it["script"]),
            recs or "none", ", ".join(it["seeds"])))
    del M

    F = ["% figures.tex -- generated by paper1a/replication/make_trace.py. Do not edit by hand.",
         "% Compiles every figure and table of the paper from the generated data files, one after the other, without",
         "% the text of the paper. Run by run_all.py --figures, or from paper1a/theory with pdflatex on this file.",
         "% References to sections and results print the numbers of the paper, of Part II and of the companions (below).",
         "% The preamble is that of the working paper (fairness-limits.tex). Each figure and table is given the number it",
         "% has in the version of the working paper that package.toml names, so that \"Figure 9\" here is Figure 9 there.",
         "\\documentclass[a4paper,10pt]{article}", "\\PassOptionsToPackage{table}{xcolor}",
         "\\usepackage{research-style}", "\\usepackage[section]{placeins}", "\\usepackage{longtable}",
         "\\usepackage{etoolbox}", "\\usepgfplotslibrary{groupplots}"]
    for m in P.INPUT.finditer(P.strip_comments((P.THEORY / "shared-data.tex").read_text(encoding="utf-8"))):
        F.append("\\input{%s}" % m.group(1))
    F.append("\\input{shared-macros}")
    files_in = [f["file"] for f in fl if Path(f["file"]).name.startswith(("fig-", "tab-"))]
    refs = set()
    for src in dict.fromkeys(files_in):
        refs |= set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}|\\xrefp?\{[^}]*\}\{([^}]+)\}",
                               P.strip_comments((P.ROOT / src).read_text(encoding="utf-8"))))
    refs = {x for pair in refs for x in pair if x}
    own = set()
    for src in dict.fromkeys(files_in):
        own |= set(re.findall(r"\\label\{([^}]+)\}", P.strip_comments((P.ROOT / src).read_text(encoding="utf-8"))))
    refs -= own
    known = {**printed_labels_all()}
    F.append("%% the numbers of the %d labels that these figures and tables cite" % len(refs))
    for lab in sorted(refs):
        e = known.get(lab)
        if e is not None:
            F.append("\\expandafter\\gdef\\csname r@%s\\endcsname{{%s}{%s}{}{}{}}" % (lab, e["number"], e["page"]))
    cited = set()
    for src in dict.fromkeys(files_in):
        for k in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}",
                            P.strip_comments((P.ROOT / src).read_text(encoding="utf-8"))):
            cited |= {x.strip() for x in k.split(",")}
    pc = P.REPL / "paper-citations.tex"
    bib = {re.match(r"\\bibcite\{([^}]+)\}", l).group(1): l
           for l in (pc.read_text(encoding="utf-8").splitlines() if pc.exists() else []) if l.startswith("\\bibcite{")}
    F.append("%% the %d works that they cite, as the working paper numbers them" % len(cited))
    F.append("\\makeatletter")
    F += [bib[k] for k in sorted(cited) if k in bib]
    F.append("\\makeatother")
    F.append("\\emergencystretch=3em")
    F.append("% one float on a page, so that the page of each figure and table is the \\pkgfigpage that Part II prints")
    F.append("\\setcounter{totalnumber}{1}\\setcounter{topnumber}{1}\\setcounter{bottomnumber}{1}")
    F.append("% \\pkgnumber{figure or table}{prefix}{number}: the next float of that kind prints as prefix and number")
    F.append("\\newcommand{\\pkgnumber}[3]{\\setcounter{#1}{\\numexpr#3-1\\relax}"
             "\\expandafter\\renewcommand\\csname the#1\\endcsname{#2\\arabic{#1}}}")
    F.append("\\begin{document}")
    seen = set()
    for f in fl:
        src = f["file"]
        if src in seen:
            continue
        seen.add(src)
        base = Path(src).name
        if base.startswith(("fig-", "tab-")) and (P.THEORY / base).exists():
            first = next(x for x in fl if x["file"] == src)
            m = re.fullmatch(r"([A-Z]*)(\d+)", printed.get(first["label"], NOT_PRINTED)["number"])
            env = "figure" if first["env"] == "figure" else "table"
            num = "\\pkgnumber{%s}{%s}{%s}" % (env, m.group(1), m.group(2)) if m else ""
            F.append("%s\\input{%s}\\clearpage" % (num, rel_theory(src)))
    inline = sorted({f["label"] for f in fl if not Path(f["file"]).name.startswith(("fig-", "tab-"))})
    F.append("% Figures and tables whose LaTeX source is inside a section of the paper, not in a file of its own, are not")
    F.append("% compiled here: " + ", ".join(inline) + ".")
    F.append("\\end{document}")
    out[P.REPL / "figures.tex"] = "\n".join(F) + "\n"

    tpl = (P.REPL / "README.in.md").read_text(encoding="utf-8") if (P.REPL / "README.in.md").exists() else None
    if tpl is not None:
        out[P.REPL / "README.md"] = fill_readme(tpl, man, pkg, fitems, rrows, inline, files, rules, macro, used,
                                                floats_of_item, printed)
    info = dict(fitems=fitems, macro=macro, used=used, exported=exported, resolve=resolve, lines=lines, man=man,
                gen_item=gen_item, read=read, files=files, rules=rules, floats=fl)
    return out, info


def printed_labels_all() -> dict:
    """Every label the figures can cite: the paper's and Part II's under their own names, and the companions' frozen
    labels under the prefix the paper gives them (B-, C-, H-, I-, J-)."""
    L = P.printed_labels()
    out = {**L["working paper"], **L["README Part II"]}
    for pre, f in (("B-", "1b"), ("C-", "1c"), ("H-", "1h"), ("I-", "1i"), ("J-", "1j")):
        for lab, e in P.read_labels(P.PAPER / "cited" / ("%s-labels.tex" % f)).items():
            out[pre + lab] = e
    return out


UP = ".."


def rel_theory(path: str) -> str:
    """A path of the package as LaTeX reads it from paper1a/theory."""
    if path.startswith("paper1a/theory/"):
        return path[len("paper1a/theory/"):-4]
    return UP + "/" + path[len("paper1a/"):-4]


def find_commands(obj, acc):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "command" and isinstance(v, (str, list)):
                acc.add(v if isinstance(v, str) else " ".join(map(str, v)))
            else:
                find_commands(v, acc)
    elif isinstance(obj, list):
        for v in obj[:200]:
            find_commands(v, acc)


SOURCE_WORDS = {"run": "written into the record by the run", "readme": "the README or `repro.py` of the record folder",
                "script head": "the usage line at the head of the script", "folder": "the scripts kept in the record folder",
                "not recorded": "not recorded"}


def md_table(header, rows, widths=None):
    widths = widths or [1] * len(header)
    L = ["| " + " | ".join(header) + " |", "|" + "".join("-" * (3 * w) + "|" for w in widths)]
    L += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(L)


def float_name(f: dict) -> str:
    """'Figure 9, page 89 (`Figure 11 (fig:band)`, item `fig-band`): The band ...' (Part II's floats: 'page 4 of Part II')."""
    pr = f["printed"]
    page = ("page %s of Part II" if pr["document"] == "README Part II" else "page %s") % pr["page"]
    return "%s, %s (`%s`, item `%s`): %s" % (P.printed_name(pr), page, f["label"], f["id"], pr["title"])


def journal_sentence(n: int) -> str:
    if n == 0:
        return ("In this version the journal version numbers every figure, table, section and result as the working "
                "paper does, so no number in brackets occurs.")
    return ("In this version the journal version numbers %d labels differently, and each such number is given in "
            "brackets." % n)


def fill_readme(tpl, man, pkg, fitems, rrows, inline, files, rules, macro, used, floats_of_item, printed):
    def code(s):
        return "`%s`" % s

    def item_cell(i):
        fl = floats_of_item.get(i["id"], [])
        return code(i["id"]) + ((": " + ", ".join(P.printed_name(f["printed"], journal=False) for f in fl))
                                if fl else "")

    it_rows = [[item_cell(i), code(i["script"].replace("paper1a/code/", "")), i["tier"],
                i["seconds"] if i["tier"] != "smoke" else "< 5", i.get("full_seconds", ""),
                ", ".join(code(g.replace("paper1a/theory/", "")) for g in i["generated"]), ", ".join(i["seeds"]),
                i["kind"]] for i in man["item"]]
    f_rows = []
    for f in fitems:
        f_rows.append([float_name(f), code(f["file"].replace("paper1a/theory/", "")),
                       ", ".join(code(i) for i in f["number_items"]) or "none: no generated number (Part II, Appendix R4.1, says how it was drawn)",
                       ", ".join("copied from another paper (Section 2.3 names the source)"
                                 if s.endswith("CITED.md") else code(s.replace("paper1a/code/", ""))
                                 for s in f["scripts"])])
    documented = sum(1 for r in rrows if r[4])
    with_cmd = sum(1 for r in rrows if r[6])
    read_rows = sum(1 for r in rrows if r[3] or r[2])
    quick = sum(i["seconds"] for i in man["item"])
    smoke = sum(i["seconds"] for i in man["item"] if i["tier"] == "smoke")
    full = sum(i.get("full_seconds", i["seconds"]) for i in man["item"])
    classes = {}
    for f in files:
        k = P.file_class(f, rules)[0]
        classes[k] = classes.get(k, 0) + 1
    subs = {
        "ITEMS_TABLE": md_table(["Item: the figures and tables it draws numbers for", "Script (in `paper1a/code/`)", "Tier", "Quick, seconds", "Full, seconds",
                                 "Writes (in `paper1a/theory/`)", "Master seeds", "Kind of numbers"], it_rows,
                                [5, 8, 2, 2, 2, 7, 3, 8]),
        "FLOATS_TABLE": md_table(["As printed (LaTeX label, item): title", "Drawn by (in `paper1a/theory/`)",
                                  "Numbers from items", "Scripts"], f_rows, [12, 6, 6, 7]),
        "JOURNAL_DIFFER_SENTENCE": journal_sentence(sum(1 for r in printed.values()
                                                        if r["journal_number"] != r["number"])),
        "N_ITEMS": len(man["item"]), "N_FLOATS": len(fitems), "N_MACROS": len(macro),
        "N_MACROS_PRINTED": len(used), "N_RECORDS": len(rrows), "N_RECORDS_DOC": documented,
        "N_RECORDS_CMD": with_cmd, "N_RECORDS_USED": read_rows,
        "QUICK_MINUTES": round(quick / 60), "SMOKE_SECONDS": smoke, "FULL_MINUTES": round(full / 60),
        "N_INLINE": len(inline),
        "INLINE_LABELS": ", ".join("%s (%s)" % (P.printed_name(printed[x], journal=False), code(x)) if x in printed
                                   else code(x) for x in inline),
        "N_CODE": classes.get("support", 0), "N_RECORD_FILES": classes.get("record", 0),
        "N_FIGSRC": classes.get("figure-source", 0),
        "TITLE": pkg["title"], "PAPER_TITLE": pkg["paper_title"], "AUTHOR": pkg["author"], "URL": pkg["url"],
        "DOI": pkg["concept_doi"], "RELEASE": pkg["release"], "PAPER_VERSION": pkg["working_paper_version"],
        "RECORDS_HOW_TABLE": md_table(
            ["Record (in `paper1a/results/`)", "Scripts", "Commands", "Where the command is documented",
             "Solver hours of the saved run"],
            [[code(e["path"].replace("paper1a/results/", "")),
              ", ".join(code(x.replace("paper1a/code/", "").replace("paper1a/results/", "results/")) for x in e["scripts"]),
              "; ".join(code(c) for c in e["commands"]) or e.get("note", ""), SOURCE_WORDS[e["source"]],
              e.get("hours", "")] for e in P.load_toml("records.toml")["record"]], [6, 7, 10, 5, 2]),
        "N_RECORDS_HOW": len(P.load_toml("records.toml")["record"]),
        "N_HOW_RUN": sum(e["source"] in ("run", "readme") for e in P.load_toml("records.toml")["record"]),
        "N_HOW_HEAD": sum(e["source"] == "script head" for e in P.load_toml("records.toml")["record"]),
        "N_HOW_FOLDER": sum(e["source"] == "folder" for e in P.load_toml("records.toml")["record"]),
        "N_HOW_NONE": sum(e["source"] == "not recorded" for e in P.load_toml("records.toml")["record"]),
        "RULES_TABLE": md_table(["Rule", "Source (pages read in %s)" % re.sub(r"^\d{1,2} ", "", pkg["rules_read_on"]),
                                 "How this package meets it"],
                                [[r["rule"], r["source"], r["met"]] for r in P.load_toml("rules.toml")["rule"]],
                                [8, 7, 9]),
    }
    for k, v in subs.items():
        tpl = tpl.replace("{{%s}}" % k, str(v))

    def ref(m):
        r = printed.get(m.group(1))
        if r is None:
            raise SystemExit("README.in.md: {{REF:%s}} names a label that no labels file holds" % m.group(1))
        return "%s (`%s`)" % (P.printed_name(r), m.group(1))
    tpl = re.sub(r"\{\{REF:([^}]+)\}\}", ref, tpl)
    left = re.findall(r"\{\{[A-Z_]+\}\}", tpl)
    if left:
        raise SystemExit("README.in.md: placeholders without a value: %s" % sorted(set(left)))
    return tpl


PRINTED_HEADER = ["printed_as", "printed_in", "page", "in_journal_version", "page_in_journal_version",
                  "title", "label", "item"]


def printed_csv() -> str:
    """The printed number, page and title of every label of the working paper and of Part II of the README, from
    the labels files of the last build, with the journal version's number and page beside them."""
    rows = [[P.printed_name(r, journal=False), r["document"], r["page"], P.journal_name(r), r["journal_page"],
             r["title"], r["label"], r["item"]] for r in P.printed_rows()]
    return csv_text(PRINTED_HEADER, rows)


def main():
    if not P.in_repository():
        sys.exit("make_trace.py: the sections of the paper are not here (this is the exported package). The trace in "
                 "paper1a/replication/trace/ was generated in the repository and is exported ready-made.")
    out, info = build()
    if "--version" in sys.argv:
        ver = sys.argv[sys.argv.index("--version") + 1]
        out[P.REPL / "trace-archive" / ver / "printed.csv"] = printed_csv()
    stale = []
    for path, text in out.items():
        old = path.read_text(encoding="utf-8") if path.exists() else None
        if old != text:
            stale.append(P.rel(path))
            if "--check" not in sys.argv:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
    if "--check" in sys.argv:
        print("make_trace --check: %d generated files, %d stale%s" % (len(out), len(stale),
                                                                      (": " + ", ".join(stale)) if stale else ""))
        sys.exit(1 if stale else 0)
    print("make_trace: %d files, %d rewritten; %d macros (%d printed), %d figures and tables, %d items"
          % (len(out), len(stale), len(info["macro"]), len(info["used"]), len(info["fitems"]), len(info["man"]["item"])))


if __name__ == "__main__":
    main()
