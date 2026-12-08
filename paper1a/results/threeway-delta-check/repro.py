r"""repro.py: checks the record of the falsification checks of the independent check of the changes to Proposition 40 (prop:threeway).
  python repro.py verify    SHA-256 of the inputs, the outputs and the scripts against data_provenance.json, and the
                            findings of the run read from delta_check.json (each line says what must hold).
  python repro.py rerun     runs delta_check.py again into a temporary file and compares every field but the times.
                            The Monte Carlo parts are seeded, so the same versions of numpy and scipy give the same
                            numbers. About one and a half minutes.
  python repro.py env       prints this environment.
Run from this folder (Research\paper1a\results\threeway-delta-check). Master seed 20261116."""
import hashlib, json, platform, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
REPO = PAPER.parent


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "seconds"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def verify():
    prov = json.load(open(HERE / "data_provenance.json"))
    bad = 0
    for rel, h in list(prov["inputs"].items()) + list(prov["outputs"].items()) + list(prov["scripts"].items()):
        p = REPO / rel
        ok = p.exists() and sha(p) == h
        bad += not ok
        print(("ok  " if ok else "BAD ") + rel)
    d = json.load(open(HERE / "delta_check.json"))
    b = d["B"]["checks"]
    inward = [k for k in b if k.startswith("Table") or k.startswith("record README")]
    checks = [
        ("A: the independent value of J_a lies inside the certified enclosure", d["A"]["polar_interval_inside_certified"]),
        ("B: every printed number of the statements is on the safe side", all(v for k, v in b.items() if k not in inward)),
        ("B: the two intervals rounded to nearest do not contain the enclosure (findings D7 and D12 stand)",
         all(not b[k] for k in inward)),
        ("E: the ratio of (N1) is below the printed 1.0425 and above 1.0424 (finding D7 stands)",
         not d["E"]["N1_ratio_at_least_1_0425_as_printed"] and d["E"]["N1_ratio_at_least_1_0424"]),
        ("C: no event mismatch, and the nine valid variants pass", d["C"]["summary"]["event_mismatches_all_variants"] == 0
         and max(d["C"]["summary"][k] for k in ("valid_largest_mean_z", "valid_largest_cov_z", "valid_largest_abs_z_one",
                                                "valid_largest_abs_z_both")) < 4.5),
        ("C: the control with unequal types fails, so the check can fail",
         d["C"]["summary"]["control_unequal_types_smallest_mean_z"] > 20),
        ("D: no point of the table bound below the constant", d["D"]["smallest_pointwise_margin"] >= 0),
        ("E: lem:tw-relab (a), (b) and (N1) hold in the new letters",
         d["E"]["largest_violation_a"] < 1e-12 and d["E"]["largest_violation_b"] < 1e-12 and float(d["E"]["N1_ratio"]) >= 1),
        ("F: the ratio falls below the printed 0.82 before the relabelling (finding D4 stands)", d["F"]["below_printed_minimum"]),
    ]
    for name, ok in checks:
        bad += not ok
        print(("ok  " if ok else "BAD ") + name)
    return bad


def rerun():
    tmp = Path(tempfile.mkdtemp()) / "delta_check.json"
    subprocess.run([sys.executable, str(HERE / "delta_check.py"), str(tmp)], check=True, stdout=subprocess.DEVNULL)
    ok = strip(json.load(open(tmp))) == strip(json.load(open(HERE / "delta_check.json")))
    print(("ok  " if ok else "BAD ") + "rerun equals the saved output in every field but the times")
    return 0 if ok else 1


def env():
    import numpy, scipy, mpmath
    print(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__,
                          scipy=scipy.__version__, mpmath=mpmath.__version__)))
    return 0


if __name__ == "__main__":
    sys.exit(min(1, {"verify": verify, "rerun": rerun, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]()))
