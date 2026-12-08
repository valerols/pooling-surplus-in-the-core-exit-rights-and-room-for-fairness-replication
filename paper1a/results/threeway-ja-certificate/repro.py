r"""repro.py: checks the record of the certificate of J_a and of 1/(2 s0 J_a) (Proposition 40 (prop:threeway)).
  python repro.py verify    SHA-256 of the input, the outputs and the scripts against data_provenance.json, and the
                            summary's own consistency: the enclosure is ordered, 1/(2 s0 J_a) follows from it with
                            s0 = 1/sqrt(2 pi), the printed value rounded up is above the upper end, and the check against
                            the floating-point value passed.
  python repro.py rerun     runs the certificate again in a temporary copy and compares the summary field by field
                            (all fields but the time). Under a second.
  python repro.py env       prints this environment.
Run from this folder (Research\paper1a\results\threeway-ja-certificate). Deterministic, no seed."""
import hashlib, json, math, platform, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
REPO = PAPER.parent


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def verify():
    prov = json.load(open(HERE / "data_provenance.json"))
    bad = 0
    for rel, h in list(prov["inputs"].items()) + list(prov["outputs"].items()) + list(prov["scripts"].items()):
        p = REPO / rel
        ok = p.exists() and sha(p) == h
        bad += not ok
        print(("ok  " if ok else "BAD ") + rel)
    d = json.load(open(PAPER / "results" / "threeway_ja_certified.json"))
    s0 = 1 / math.sqrt(2 * math.pi)
    checks = [("J_a enclosure ordered", 0 < d["J_a_lower"] <= d["J_a_upper"]),
              ("local from J_a (to 1e-12)", abs(d["local_upper"] - 1 / (2 * s0 * d["J_a_lower"])) < 1e-12 * d["local_upper"]
               and abs(d["local_lower"] - 1 / (2 * s0 * d["J_a_upper"])) < 1e-12 * d["local_lower"]),
              ("printed value rounded up is above the upper end", float(d["local_rounded_up_3"]) >= d["local_upper"]),
              ("check against the floating-point value passed", d["check_float"]["agree_to_1e_3"] is True)]
    for name, ok in checks:
        bad += not ok
        print(("ok  " if ok else "BAD ") + name)
    print(f"J_a in [{d['J_a_lower']:.12f}, {d['J_a_upper']:.12f}], 1/(2 s0 J_a) in [{d['local_lower']:.12f}, "
          f"{d['local_upper']:.12f}], printed {d['local_rounded_up_3']}")
    return bad


def rerun():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "paper1a" / "code").mkdir(parents=True); (tmp / "paper1a" / "results").mkdir(parents=True)
    shutil.copytree(PAPER / "code" / "checks", tmp / "paper1a" / "code" / "checks")
    shutil.copy(PAPER / "results" / "three_way.json", tmp / "paper1a" / "results" / "three_way.json")
    subprocess.run([sys.executable, "checks/certify_threeway_ja.py"], cwd=tmp / "paper1a" / "code", check=True)
    new = json.load(open(tmp / "paper1a" / "results" / "threeway_ja_certified.json"))
    old = json.load(open(PAPER / "results" / "threeway_ja_certified.json"))
    new.pop("seconds"); old.pop("seconds")
    shutil.rmtree(tmp)
    ok = new == old
    print(("ok  " if ok else "BAD ") + "rerun equals the saved summary in every field but the time")
    return 0 if ok else 1


def env():
    import numpy, scipy
    try:
        import flint; fv = flint.__version__
    except Exception:
        fv = None
    print(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__,
                          scipy=scipy.__version__, python_flint=fv)))
    return 0


if __name__ == "__main__":
    sys.exit(min(1, {"verify": verify, "rerun": rerun, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]()))
