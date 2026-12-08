r"""repro.py: the check record of the independent check of Proposition 40 (prop:threeway) (Section 4).
  python repro.py verify       SHA-256 of the scripts and outputs against data_provenance.json, and the verdicts.
  python repro.py checks       reruns the six falsification checks (scripts/check_*.py) into outputs/, about 3 minutes
                               on 4 cores; prints each verdict and the time.
  python repro.py certificate  reruns the record of the cover: its repro.py verify and recheck (about 90 s) and the
                               exact independent check through run_recheck_redirected.py (about 20 s), into outputs/.
  python repro.py provenance   rewrites data_provenance.json from the files as they are (after a rerun).
  python repro.py env          prints this environment.
Run from this folder (Research\paper1a\results\prop-threeway-check). Master seed 20261113 (scripts/common.py); every
random draw uses numpy default_rng([20261113, check, part]); the Arb parts are deterministic."""
import hashlib, json, platform, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CHECKS = ["check_relab", "check_angle", "check_worst_leaf", "check_tables", "check_constants", "check_float_steps"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def files():
    return sorted([p for p in (HERE / "scripts").glob("*.py")] + [HERE / "run_recheck_redirected.py", HERE / "repro.py"]
                  + [p for p in (HERE / "outputs").iterdir() if p.suffix in (".json", ".txt")])


def provenance():
    prov = dict(note="SHA-256 of every script and output of this record, paths relative to the repository root",
                files={str(p.relative_to(REPO)).replace("\\", "/"): sha(p) for p in files()},
                inputs={r: sha(REPO / r) for r in (
                    "paper1a/results/threeway_constant_certified.json", "paper1a/results/threeway_infimum_certified.json",
                    "paper1a/code/checks/threeway_cert_lib.py", "paper1a/code/checks/certify_threeway_infimum.py",
                    "paper1a/code/checks/recheck_threeway_infimum.py", "paper1a/code/checks/certify_threeway_constant.py")})
    with open(HERE / "data_provenance.json", "w", newline="\n") as fh:
        json.dump(prov, fh, indent=1); fh.write("\n")
    return 0


def verify():
    prov = json.load(open(HERE / "data_provenance.json")); bad = 0
    for rel, h in list(prov["files"].items()) + list(prov["inputs"].items()):
        ok = (REPO / rel).exists() and sha(REPO / rel) == h
        bad += not ok; print(("ok  " if ok else "BAD ") + rel)
    for c in CHECKS:
        v = json.load(open(HERE / "outputs" / f"{c}.json")).get("verdict")
        bad += v != "pass"; print(("ok  " if v == "pass" else "BAD ") + f"{c}: {v}")
    a = json.load(open(HERE / "outputs" / "recheck_rerun.json"))
    ok = a["strict_failures"] == 0 and a["same_counts_as_run"] and a["N1_exact"] and a["N2_exact"]
    bad += not ok; print(("ok  " if ok else "BAD ") + "exact independent check rerun")
    return bad


def checks():
    bad = 0
    for c in CHECKS:
        t0 = time.time()
        r = subprocess.run([sys.executable, f"{c}.py", f"../outputs/{c}.json"], cwd=HERE / "scripts",
                           capture_output=True, text=True)
        open(HERE / "outputs" / f"{c}.txt", "w", newline="\n").write(r.stdout + r.stderr)
        v = json.load(open(HERE / "outputs" / f"{c}.json")).get("verdict") if r.returncode == 0 else "error"
        bad += v != "pass"
        print(f"{'ok  ' if v == 'pass' else 'BAD '}{c}: {v} ({time.time() - t0:.0f} s)", flush=True)
    return bad


def certificate():
    rec = REPO / "paper1a" / "results" / "threeway-infimum-certificate"
    bad = 0
    for args, out in ((["repro.py", "verify"], "repro_verify.txt"), (["repro.py", "recheck"], "repro_recheck.txt")):
        t0 = time.time()
        r = subprocess.run([sys.executable] + args, cwd=rec, capture_output=True, text=True)
        open(HERE / "outputs" / out, "w", newline="\n").write(r.stdout + r.stderr + f"exit {r.returncode}, {time.time() - t0:.0f} s\n")
        bad += r.returncode != 0; print(f"{'ok  ' if r.returncode == 0 else 'BAD '}{' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, "run_recheck_redirected.py", "4"], cwd=HERE, capture_output=True, text=True)
    open(HERE / "outputs" / "recheck_rerun.txt", "w", newline="\n").write(r.stdout + r.stderr + f"exit {r.returncode}, {time.time() - t0:.0f} s\n")
    bad += r.returncode != 0; print(f"{'ok  ' if r.returncode == 0 else 'BAD '}exact recheck", flush=True)
    return bad


def env():
    import numpy, scipy, flint
    print(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), numpy=numpy.__version__,
                          scipy=scipy.__version__, python_flint=flint.__version__)))
    return 0


if __name__ == "__main__":
    sys.exit(min(1, {"verify": verify, "checks": checks, "certificate": certificate, "provenance": provenance,
                     "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]()))
