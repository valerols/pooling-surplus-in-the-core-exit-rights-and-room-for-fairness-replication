r"""repro.py: checks the record of the second-moment probe (a working note, step 4).
  python repro.py verify   -> SHA-256 of the outputs and the script against data_provenance.json
                              (LF bytes; a CRLF working copy with the same content is accepted)
  python repro.py env      -> prints the current environment (platform, Python, numpy, scipy) for comparison
Run from this folder (Research\paper1a\results\second-moment-probe)."""
import hashlib, json, platform, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]


def sha_set(p):
    b = open(p, "rb").read()
    return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()}


def verify():
    prov = json.load(open(HERE / "data_provenance.json")); bad = 0
    for group in ("outputs", "scripts", "inputs"):
        for rel, h in prov[group].items():
            p = PAPER / rel; ok = p.exists() and h in sha_set(p); bad += not ok
            print(("ok  " if ok else "BAD ") + rel)
    print("verify:", "pass" if bad == 0 else f"{bad} mismatches")
    return bad


def env():
    import numpy, scipy
    print(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__))
    return 0


if __name__ == "__main__":
    sys.exit({"verify": verify, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]())
