r"""repro.py: checks the record of the certificate for the infimum of Proposition 36 (prop:threeway) (outcome A).
  python repro.py verify    SHA-256 of the scripts and outputs against data_provenance.json, and the summary
                            recomputed from the saved blocks (counts, exact volume, smallest C ratio, outcome).
  python repro.py recheck   recomputes from the saved inputs, in this environment, and compares exactly with the saved
                            blocks: the whole cover (from the saved node table), the local checks (from the saved
                            tables), a sample of node values (from the saved tables) and a sample of table cells.
                            About 90 seconds on 4 cores.
  python repro.py env       prints this environment (platform, Python, numpy, scipy, python-flint).
Run from this folder (Research\paper1a\results\threeway-infimum-certificate). Deterministic, no seed."""
import hashlib, json, sys, platform
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
REPO = PAPER.parent
RUN = HERE / "run"
NODE_SAMPLE = [0, 1, 37, 128, 200, 255, 256]
CELL_SAMPLE = [0, 650, 800, 1300, 2295, 3100, 3700, 4200, 4434]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def norm(x):
    return json.loads(json.dumps(x))


def driver():
    sys.path.insert(0, str(PAPER / "code" / "checks"))
    import certify_threeway_infimum as D
    return D


def verify():
    prov = json.load(open(HERE / "data_provenance.json"))
    bad = 0
    for rel, h in list(prov["inputs"].items()) + list(prov["outputs"].items()) + list(prov["scripts"].items()):
        p = REPO / rel
        ok = p.exists() and sha(p) == h
        bad += not ok
        print(("ok  " if ok else "BAD ") + rel)
    res = []
    for f in sorted((RUN / "cover").glob("block_*.json")):
        res += json.load(open(f))["results"]
    vol = sum(Fraction(r["volume"]) for r in res)
    counts = {k: sum(r["counts"][k] for r in res) for k in res[0]["counts"]}
    minC = min((r["minC"] for r in res if r["minC"]), key=lambda x: x[0])
    loc = json.load(open(RUN / "local.json"))
    summ = json.load(open(PAPER / "results" / "threeway_infimum_certified.json"))
    outcome = "C" if not (loc["N1_holds"] and loc["N2_holds"]) else ("A" if counts["stuck"] == 0 else "B")
    checks = [("top boxes", len(res) == 256), ("volume exactly 1", vol == 1),
              ("counts as in the summary", counts == summ["counts"]),
              ("smallest C ratio as in the summary", norm(minC) == summ["smallest_C_ratio"]),
              ("smallest C ratio >= lower end of ln3/(s0 J31)", minC[0] >= summ["theta_first_lower"]),
              ("outcome " + outcome + " as in the summary", outcome == summ["outcome"])]
    for name, ok in checks:
        bad += not ok
        print(("ok  " if ok else "BAD ") + name)
    print(f"leaves {counts}, volume {vol}, outcome {outcome}")
    return bad


def recheck():
    import time
    from multiprocessing import Pool
    D = driver()
    from flint import arb
    import threeway_cert_lib as C
    bad = 0
    t0 = time.time()
    rows = {r["i"]: r for r in D.load_tables()}
    for i in CELL_SAMPLE:
        kl, kr = D.EDGES[i], D.EDGES[i + 1]
        ang = kr > D.ANG_LO and kl < D.ANG_HI
        C._GCACHE.clear()
        new = norm(dict(i=i, kl=kl, kr=kr, angles=ang, **C.cell_primitives(kl, kr, ang)))
        ok = new == norm(rows[i])
        bad += not ok
        print(("ok  " if ok else "BAD ") + f"table cell {i} (kappa {kl:.4g}-{kr:.4g})", flush=True)
    saved = json.load(open(RUN / "local.json"))
    import shutil, tempfile
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(RUN / "tables", tmp / "tables")
    D.RUN = tmp
    new = D.stage_local(1)
    D.RUN = RUN
    shutil.rmtree(tmp)
    ok = norm(new) == saved
    bad += not ok
    print(("ok  " if ok else "BAD ") + "local checks (N1), (N2)", flush=True)
    T = D.load_nodes()
    cells = [D.Cell(r) for r in D.load_tables()]
    nb = 0
    for i1 in NODE_SAMPLE:
        for i2 in range(i1, D.NG + 1):
            nb += D.jbar(cells, i1, i2) != T[(i1, i2)]
    bad += nb > 0
    print(("ok  " if nb == 0 else "BAD ") + f"node rows {NODE_SAMPLE} ({nb} differences)", flush=True)
    saved = []
    for f in sorted((RUN / "cover").glob("block_*.json")):
        saved += json.load(open(f))["results"]
    with Pool(initializer=D._init_cover) as pool:
        new = pool.map(D._cover_task, D.top_boxes(), chunksize=1)
    nd = sum(norm(a) != b for a, b in zip(new, saved))
    bad += nd > 0
    print(("ok  " if nd == 0 else "BAD ") + f"cover: 256 top boxes recomputed, {nd} differ", flush=True)
    print(f"recheck {'passed' if bad == 0 else 'FAILED'} in {time.time() - t0:.0f} s")
    return bad


def env():
    import numpy, scipy
    try:
        import flint; fv = flint.__version__
    except Exception:
        fv = None
    print(json.dumps(dict(platform=platform.platform(), processor=platform.processor(), python=platform.python_version(),
                          numpy=numpy.__version__, scipy=scipy.__version__, python_flint=fv)))
    return 0


if __name__ == "__main__":
    sys.exit(min(1, {"verify": verify, "recheck": recheck, "env": env}[sys.argv[1] if len(sys.argv) > 1 else "verify"]()))
