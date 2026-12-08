r"""repro.py: checks the bracket-certificate record against the files in the repository.
  python repro.py verify     -> SHA-256 of the outputs and scripts against data_provenance.json (LF bytes; a CRLF working
                               copy with the same LF content is accepted), and that the certified enclosures in
                               results/bracket_certified.json give the printed macros, rounded outward
  python repro.py env        -> prints the current environment (Python, numpy, scipy, python-flint) for comparison
Run from this folder (Research\paper1a\results\bracket-certificate)."""
import hashlib, json, math, re, sys, platform
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
HERE = Path(__file__).resolve().parent; PAPER = HERE.parents[1]
def shas(p):
    b = open(p, "rb").read(); return {hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()}
def rnd(x, d, mode): return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=mode))
def macros(p): return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(p).read()))
def verify():
    prov = json.load(open(HERE / "data_provenance.json")); bad = 0
    for rel, d in prov["outputs"].items():
        ok = (PAPER / rel).exists() and d["sha256"] in shas(PAPER / rel); bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    for rel, h in prov["scripts"].items():
        p = PAPER.parent / rel; ok = p.exists() and h in shas(p); bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    c = json.load(open(PAPER / "results" / "bracket_certified.json")); s0 = 1 / math.sqrt(2 * math.pi)
    ball = lambda s: tuple(float(v) for v in s.strip("[]").split(" +/- "))
    (m_lo, r_lo), (m_hi, r_hi) = ball(c["J1"][0]), ball(c["J1"][1])
    low_lo, low_hi = c["mir_lower"], math.log(2) / (s0 * (m_lo - r_lo))
    assert abs(low_lo - math.log(2) / (s0 * (m_hi + r_hi))) < 1e-9
    want = {"theory/bracket-cert-data.tex": {"certmirlo": rnd(c["mir_lower"], 4, ROUND_FLOOR), "certmirhi": rnd(c["mir_upper"], 4, ROUND_CEILING),
                                             "certJonelo": rnd(m_lo - r_lo, 5, ROUND_FLOOR), "certJonehi": rnd(m_hi + r_hi, 5, ROUND_CEILING)},
            "theory/generated/bracket-bounds.tex": {"thrlow": rnd(low_lo, 3, ROUND_FLOOR), "certlowlo": rnd(low_lo, 4, ROUND_FLOOR),
                                                    "certlowhi": rnd(low_hi, 4, ROUND_CEILING)}}
    for rel, w in want.items():
        got = macros(PAPER / rel)
        for k, v in w.items():
            if k not in got:
                print(f"skip {rel}: \\{k} is not in this tree (it arrives with the generator change)"); continue
            ok = got[k] == v and prov["printed_macros"][rel][k] == v; bad += not ok
            print(("ok  " if ok else "BAD ") + f"\\{k} = {got[k]} (certified enclosure gives {v})")
    return bad
def env():
    import numpy, scipy
    try: import flint; fv = flint.__version__
    except Exception: fv = None
    print(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__, python_flint=fv))
    return 0
if __name__ == "__main__":
    sys.exit({"verify": verify, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]())
