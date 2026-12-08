"""predict_tightness_n25_theta400.py: the out-of-sample prediction for the tightness cell n = 25, theta = 400, saved before the run.

  python checks/predict_tightness_n25_theta400.py             # write the prediction (refuses to overwrite it)
  python checks/predict_tightness_n25_theta400.py --evaluate  # once the cell exists: compare, write the evaluation, no refit

Prediction (read only, before any theta = 400 instance exists): from the 40 stored n = 25 instances of the core run
(theta = 100 and 200, verify_tightness_light_core.jsonl) only.
  Model A: 1 - r = g + b theta^-1/2 (positive limit), exactly identified by the two cell means.
  Model B: log(1 - r) = alpha + s log theta (limit 0), fitted to the two cells' mean of log(1 - r), predicting the
           geometric mean, as in verify_tightness_light.py --summary --ext.
Uncertainty: (1) parameter uncertainty, by resampling instances within each cell (2,000 replicates); (2) a predictive
interval for the observed mean of 20 new instances, adding the sampling noise of a 20-instance mean, taken from the
theta = 200 cell's spread (the instances' 1 - r) and scaled by the ratio of the predicted means (to theta = 400).
The evaluation compares the observed theta = 400 cell with these saved numbers only. It does not refit anything;
refitting with the new cell (analyze_tightness_sim.py) is a separate, later step.
Seed [20261028, 25, 400].
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[2] / "results"
OUT = RES / "tightness_n25_theta400_prediction.json"
EVAL = RES / "tightness_n25_theta400_evaluation.json"
SEED = [20261028, 25, 400]
REPS = 2000
K_NEW = 20


def cells():
    c = {}
    for r in map(json.loads, open(RES / "verify_tightness_light_core.jsonl")):
        if r.get("ok") and r["n"] == 25 and r["theta"] in (100, 200):
            c.setdefault(int(r["theta"]), []).append(1 - r["r"])
    return {t: np.array(v) for t, v in c.items()}


def predict_from(c):
    y1, y2 = c[100].mean(), c[200].mean()
    x1, x2 = 100 ** -0.5, 200 ** -0.5
    b = (y1 - y2) / (x1 - x2)
    g = y1 - b * x1
    pa = g + b * 400 ** -0.5
    l1, l2 = np.log(c[100]).mean(), np.log(c[200]).mean()
    s = (l2 - l1) / (np.log(200) - np.log(100))
    a = l1 - s * np.log(100)
    pb = float(np.exp(a + s * np.log(400)))
    return float(pa), pb, float(g), float(b), float(s)


def main():
    if "--evaluate" in sys.argv:
        return evaluate()
    if OUT.exists():
        sys.exit(f"{OUT.name} exists: the prediction is saved once and never overwritten")
    obs = [r for r in map(json.loads, open(RES / "verify_tightness_light_ext.jsonl")) if r["n"] == 25 and r["theta"] == 400]
    if obs:
        sys.exit("theta = 400 instances for n = 25 already exist: a prediction now would not be out of sample")
    c = cells()
    pa, pb, g, b, s = predict_from(c)
    rng = np.random.default_rng(SEED)
    ba, bb = [], []
    for _ in range(REPS):
        cb = {t: v[rng.integers(0, len(v), len(v))] for t, v in c.items()}
        x = predict_from(cb)
        ba.append(x[0]); bb.append(x[1])
    ba, bb = np.array(ba), np.array(bb)
    sd_a = c[200].std(ddof=1) * pa / c[200].mean() / np.sqrt(K_NEW)
    sd_b = np.log(c[200]).std(ddof=1) / np.sqrt(K_NEW)
    pred_a = ba + rng.normal(0, sd_a, REPS)
    pred_b = bb * np.exp(rng.normal(0, sd_b, REPS))
    q = lambda v: [float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=RES.parent).stdout.strip()
    out = dict(cell=dict(n=25, theta=400, instances_expected=K_NEW), data=dict(file="verify_tightness_light_core.jsonl",
               thetas=[100, 200], instances={str(t): int(len(v)) for t, v in c.items()},
               mean_1mr={str(t): float(v.mean()) for t, v in c.items()}),
               model_A=dict(g=g, b=b, prediction_mean_1mr=pa, parameter_ci90=q(ba), predictive_ci90=q(pred_a),
                            predictive_sd=float(pred_a.std())),
               model_B=dict(s=s, prediction_geomean_1mr=pb, parameter_ci90=q(bb), predictive_ci90=q(pred_b),
                            predictive_sd_log=float(np.log(pred_b).std())),
               saved_at_commit=commit, seed=SEED, replicates=REPS)
    OUT.write_text(json.dumps(out, indent=1))
    txt = [f"Saved prediction for tightness, n = 25, theta = 400 (before the run; data at commit {commit}).",
           f"From n = 25, theta = 100 and 200 only: mean 1 - r = {c[100].mean():.4f} ({len(c[100])} instances) and "
           f"{c[200].mean():.4f} ({len(c[200])} instances).",
           f"Model A (1 - r = g + b theta^-1/2): g = {g:.4f}, b = {b:.3f}. Predicted mean 1 - r at theta 400: {pa:.4f}; "
           f"parameter 90% interval [{q(ba)[0]:.4f}, {q(ba)[1]:.4f}]; predictive 90% interval for a {K_NEW}-instance "
           f"mean [{q(pred_a)[0]:.4f}, {q(pred_a)[1]:.4f}].",
           f"Model B (power law to 0): s = {s:.3f}. Predicted geometric mean 1 - r: {pb:.4f}; parameter 90% interval "
           f"[{q(bb)[0]:.4f}, {q(bb)[1]:.4f}]; predictive 90% interval [{q(pred_b)[0]:.4f}, {q(pred_b)[1]:.4f}].",
           "Evaluate with --evaluate once the cell exists. The evaluation does not refit."]
    (RES / "tightness_n25_theta400_prediction.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


def evaluate():
    import datetime
    import platform
    import scipy
    P = json.loads(OUT.read_text())
    rows = []
    for line in open(RES / "verify_tightness_light_ext.jsonl"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["n"] == 25 and r["theta"] == 400:
            rows.append(r)
    ok = [r for r in rows if r.get("ok")]
    failed = [r for r in rows if not r.get("ok") or r.get("status") == "failed"]
    y = np.array([1 - r["r"] for r in ok])
    if not len(y):
        sys.exit("no n = 25, theta = 400 instances yet")
    A, B = P["model_A"], P["model_B"]
    m, gm = float(y.mean()), float(np.exp(np.log(y).mean()))
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=RES.parent).stdout.strip()
    secs = np.array([r["seconds"] for r in ok])
    slow = max(ok, key=lambda r: r["seconds"])
    res = dict(instances=int(len(y)), observed_mean_1mr=m, observed_geomean_1mr=gm,
               A=dict(target="arithmetic mean of 1 - r", predicted=A["prediction_mean_1mr"],
                      predictive_ci90=A["predictive_ci90"],
                      inside_predictive_ci90=bool(A["predictive_ci90"][0] <= m <= A["predictive_ci90"][1]),
                      z=float((m - A["prediction_mean_1mr"]) / A["predictive_sd"])),
               B=dict(target="geometric mean of 1 - r", predicted=B["prediction_geomean_1mr"],
                      predictive_ci90=B["predictive_ci90"],
                      inside_predictive_ci90=bool(B["predictive_ci90"][0] <= gm <= B["predictive_ci90"][1]),
                      z=float((np.log(gm) - np.log(B["prediction_geomean_1mr"])) / B["predictive_sd_log"])),
               note=("A and B are evaluated against different statistics and their predictive intervals overlap; "
                     "they are not ranked. Inclusion in a 90% interval does not show that a model is correct."),
               counts=dict(planned=K_NEW, rows=len(rows), successful=len(ok), failed=len(failed),
                           incomplete=K_NEW - len({r["rep"] for r in rows})),
               runtime_seconds=dict(min=float(secs.min()), median=float(np.median(secs)), mean=float(secs.mean()),
                                    max=float(secs.max()), sd=float(secs.std(ddof=1)),
                                    slowest=dict(rep=int(slow["rep"]), seconds=float(slow["seconds"])),
                                    over_600_min={str(r["rep"]): float(r["seconds"]) for r in ok if r["seconds"] > 36000}),
               provenance=dict(command_line=" ".join(["python"] + sys.argv),
                               script="predict_tightness_n25_theta400.py --evaluate",
                               script_version=git("hash-object", str(Path(__file__).resolve())),
                               code_and_data_commit=git("rev-parse", "--short", "HEAD"),
                               prediction_saved_at_commit=P.get("saved_at_commit"),
                               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                               timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                               amended_after_prediction=True,
                               amendment=("evaluate() was amended after the prediction was saved, to add these "
                                          "metadata and the text report and to drop the model ranking; the "
                                          "prediction computation and files are unchanged")))
    EVAL.write_text(json.dumps(res, indent=1))
    t = [f"Held-out evaluation of the saved prediction for tightness, n = 25, theta = 400 (prediction saved at "
         f"{P.get('saved_at_commit')}, evaluated at {res['provenance']['code_and_data_commit']}).",
         f"Instances: {len(ok)} successful of {K_NEW} planned, {len(failed)} failed, "
         f"{res['counts']['incomplete']} incomplete.",
         f"Runtime per instance (s): min {secs.min():.0f}, median {np.median(secs):.0f}, mean {secs.mean():.0f}, "
         f"max {secs.max():.0f} (rep {slow['rep']}), sd {secs.std(ddof=1):.0f}.",
         "Instances over 600 minutes: " + ", ".join(f"rep {r['rep']} {r['seconds']:.0f} s ({r['seconds'] / 60:.1f} min)"
                                                    for r in sorted(ok, key=lambda r: r["rep"]) if r["seconds"] > 36000) + ".",
         f"Model A, against the observed arithmetic mean of 1 - r: observed {m:.4f}, predicted {A['prediction_mean_1mr']:.4f}, "
         f"saved 90% predictive interval [{A['predictive_ci90'][0]:.4f}, {A['predictive_ci90'][1]:.4f}], "
         f"{'inside' if res['A']['inside_predictive_ci90'] else 'outside'}, z {res['A']['z']:+.2f}.",
         f"Model B, against the observed geometric mean of 1 - r: observed {gm:.4f}, predicted "
         f"{B['prediction_geomean_1mr']:.4f}, saved 90% predictive interval [{B['predictive_ci90'][0]:.4f}, "
         f"{B['predictive_ci90'][1]:.4f}], {'inside' if res['B']['inside_predictive_ci90'] else 'outside'}, "
         f"z {res['B']['z']:+.2f}.",
         res["note"],
         f"Script: {res['provenance']['script']} (blob {res['provenance']['script_version']}), amended after the "
         f"prediction (metadata and report only). Python {res['provenance']['python']}, numpy {np.__version__}, "
         f"scipy {scipy.__version__}. Command: {res['provenance']['command_line']}."]
    (RES / "tightness_n25_theta400_evaluation.txt").write_text("\n".join(t) + "\n")
    print("\n".join(t))


if __name__ == "__main__":
    main()
