r"""repro.py: checks the realized-gap record against the files in the repository.
  python repro.py verify     -> SHA-256 of the outputs and scripts against data_provenance.json
  python repro.py env        -> prints the current environment (Python, numpy, scipy, python-flint) for comparison
Run from this folder (Research\paper1a\results\realized-gap)."""
import hashlib, json, sys, platform
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]
def sha(p):
    b = open(p, "rb").read(); return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()}
def verify():
    prov = json.load(open(HERE / "data_provenance.json")); bad = 0
    for rel, d in prov["outputs"].items():
        ok = d["sha256"] in sha(PAPER / rel); bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    for rel, h in prov["scripts"].items():
        p = PAPER.parent / rel
        print(("ok  " if p.exists() and h in sha(p) else "diff") + " " + rel)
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
