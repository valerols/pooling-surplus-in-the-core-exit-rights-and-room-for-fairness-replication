r"""repro.py: checks the outward-rounding record against the files in the repository.
  python repro.py verify     -> SHA-256 of the current outputs and scripts against data_provenance.json
                               ("current_outputs", "current_scripts"; LF bytes, a CRLF working copy is accepted);
                               the 2026-11-06 values in "outputs" are printed for information and not counted
  python repro.py env        -> prints the current environment (Python, numpy, scipy, python-flint) for comparison
Run from this folder (Research\paper1a\results\outward-rounding)."""
import hashlib, json, sys, platform
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def sha_lf(p):
    """SHA-256 of the file as stored, or of its LF form when the working copy has CRLF line endings."""
    b = open(p, "rb").read(); return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()}
def verify():
    prov = json.load(open(HERE / "data_provenance.json")); bad = 0
    cur = {k: v for k, v in prov["current_outputs"].items() if k != "note"}
    for rel, d in cur.items():
        p = PAPER / rel; ok = p.exists() and d["sha256"] in sha_lf(p); bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    for rel, d in prov["outputs"].items():
        if rel not in cur:
            p = PAPER / rel; same = p.exists() and d["sha256"] in sha_lf(p)
            print(("hist" if not same else "ok  ") + " " + rel + " (2026-11-06 value, not counted; see run_log.md, 2026-11-07)")
    for rel, h in prov["current_scripts"].items():
        p = PAPER.parent / rel
        print(("ok  " if p.exists() and h in sha_lf(p) else "diff") + " " + rel)
    return bad
def env():
    import numpy, scipy
    try: import flint; fv = flint.__version__
    except Exception: fv = None
    print(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__,
               scipy=scipy.__version__, python_flint=fv))
    return 0
if __name__ == "__main__":
    sys.exit({"verify": verify, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]())
