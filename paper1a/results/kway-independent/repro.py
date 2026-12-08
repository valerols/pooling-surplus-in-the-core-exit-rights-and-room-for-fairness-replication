r"""repro.py: checks the kway-independent record against the files in the repository.
  python repro.py verify     -> SHA-256 of the outputs and scripts against data_provenance.json (LF bytes; a CRLF
                               working copy with the same LF content is accepted), and theta_3 inside the Arb enclosure
  python repro.py env        -> prints the current environment for comparison
Run from this folder (Research\paper1a\results\kway-independent)."""
import hashlib, json, sys, platform
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]
def shas(p):
    b = open(p, "rb").read(); return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()}
def verify():
    prov = json.load(open(HERE / "data_provenance.json")); bad = 0
    for rel, d in prov["outputs"].items():
        ok = (PAPER / rel).exists() and d["sha256"] in shas(PAPER / rel); bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    for rel, h in prov["scripts"].items():
        p = PAPER.parent / rel; ok = p.exists() and h in shas(p); bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    r = json.load(open(PAPER / "results" / "kway_independent.json"))["check_k3_arb"]
    print(("ok  " if r["inside"] else "BAD ") + f"theta_3 = {r['theta_3']:.10f} in [{r['arb_lower']:.10f}, {r['arb_upper']:.10f}]")
    return bad + (not r["inside"])
def env():
    import numpy, scipy
    print(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__))
    return 0
if __name__ == "__main__":
    sys.exit({"verify": verify, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]())
