r"""farkas_refine.py: robustness and refinement of the Farkas-certificate bound of farkas_certificate.py.
Two weight families (Gaussian; stretched exponential exp(-(|y|/tau)^p)) on two grids (x step 0.01, u in [0, 12],
4801 points; x step 0.005, u in [0, 16], 12001 points). Deterministic, seed null.
  python checks/farkas_refine.py        # writes results/farkas_refine.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
sys.path.insert(0, str(Path(__file__).resolve().parent))
import farkas_certificate as fc
OUT = fc.RES / "farkas_refine.json"


def run(xgrid, umax, npts, label):
    fc.XS = xgrid; fc.U = np.linspace(0, umax, npts)
    g = lambda tau, p: (lambda y: np.exp(-(np.abs(y) / abs(tau)) ** abs(p)))
    r1 = minimize_scalar(lambda s: fc.theta_cert(g(s, 2))[0], bounds=(0.03, 2), method="bounded", options={"xatol": 1e-4})
    th1 = fc.theta_cert(g(r1.x, 2))
    r2 = minimize(lambda q: fc.theta_cert(g(q[0], q[1]))[0], [r1.x, 2.0], method="Nelder-Mead",
                  options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 200})
    th2 = fc.theta_cert(g(*r2.x))
    zero = fc.theta_cert(lambda y: np.zeros_like(y))
    print(f"{label}: w=0 {zero[0]:.4f} | gauss tau {r1.x:.4f} -> {th1[0]:.4f} | stretched tau {abs(r2.x[0]):.4f} "
          f"p {abs(r2.x[1]):.3f} -> {th2[0]:.4f} (binding x {th2[1]:.3f})", flush=True)
    return dict(label=label, x_points=len(xgrid), u_max=umax, u_points=npts, theta_w0=zero[0], gauss_tau=float(r1.x),
                gauss_theta=th1[0], gauss_binding_x=th1[1], stretched_tau=float(abs(r2.x[0])), stretched_p=float(abs(r2.x[1])),
                stretched_theta=th2[0], stretched_binding_x=th2[1])


def main():
    out = [run(np.linspace(0.01, 0.99, 99), 12.0, 4801, "base"), run(np.linspace(0.005, 0.995, 199), 16.0, 12001, "fine")]
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
