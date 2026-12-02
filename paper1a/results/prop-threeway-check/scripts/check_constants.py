"""Check 5: the constants in floating point, independent of the Arb scripts.
J31 = 2 int_0^inf ln(1/p3) (scipy quad, two tolerances); c_erf = int_0^inf -ln erf; the ratio in (N1) at delta0 = 0.008;
Ja = int alpha^2/(2 p3^2) and 1/(2 s0 Ja) (the second bound, printed as \\twlocal); theta = ln3/(s0 J31); the SHA-256 of
results/threeway_constant_certified.json against the input hash recorded in the run manifest of the cover."""
import hashlib, json, math, sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import erf
from common import *
from common import moments

s0 = 1 / math.sqrt(2 * math.pi)
f = lambda k: -math.log(p3(k))
J31a = 2 * (quad(f, 0, 0.1, limit=200, epsabs=1e-13)[0] + quad(f, 0.1, 9, limit=200, epsabs=1e-13)[0])
J31b = 2 * sum(quad(f, a, b, limit=400, epsabs=1e-14, epsrel=1e-13)[0] for a, b in ((0, 1e-3), (1e-3, 0.5), (0.5, 3), (3, 9)))
ce = quad(lambda t: -math.log(erf(t)), 0, 1, limit=200)[0] + quad(lambda t: -math.log(erf(t)), 1, 10)[0]
d0 = 0.008
N1 = 2 * ce * math.log(3) * math.sqrt(1 - d0) / (J31a * math.sqrt(d0) * math.log(2 * math.e / d0))
def ja(k):
    m = moments(k); return m[1] ** 2 / (2 * m[0] ** 2)
Ja = 2 * (quad(ja, 1e-6, 1, limit=200)[0] + quad(ja, 1, 9, limit=200)[0] + 1e-6 * 0.5)
root = Path(__file__).resolve().parents[3]
h = hashlib.sha256(open(root / "results" / "threeway_constant_certified.json", "rb").read()).hexdigest()
man = [json.loads(l) for l in open(root / "results" / "threeway-infimum-certificate" / "run_manifest.json")]
rec = man[0]["input_sha256"]["paper1a/results/threeway_constant_certified.json"]
res = dict(J31_quad=J31a, J31_quad_tight=J31b, J31_certified=[3.72283342024194, 3.72283342290861],
           J31_inside=bool(3.72283342024194 - 1e-9 <= J31b <= 3.72283342290861 + 1e-9), theta=math.log(3) / (s0 * J31b),
           c_erf=ce, N1_ratio=N1, Ja=Ja, second_bound=1 / (2 * s0 * Ja), J31_input_sha_matches_manifest=bool(h == rec))
res["verdict"] = "pass" if res["J31_inside"] and res["J31_input_sha_matches_manifest"] and N1 > 1 else "FAIL"
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "../outputs/check_constants.json", "w"), indent=1)
print(json.dumps(res, indent=1))
