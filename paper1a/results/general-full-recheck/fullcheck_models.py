"""fullcheck_models.py: the models of the recheck's computations and the explicit constants of Assumption 4 (ass:general).

Model "three inputs" (the Example after Assumption 4 (ass:general)): K = 3 systems, y_itk = A_tk + e_itk with
  A_tk = base + G_tk (k = 1, 2), A_t3 = base + G_t3 - shift, G_tk i.i.d. uniform on [0, ell],
  e_itk = beta_ik + u_itk, beta_ik fixed types uniform on [-hb, hb] (drawn once per game), u_itk i.i.d. uniform
  on [-h, h]. Active pair (1, 2): a_t = G_t1 - G_t2, b_it = beta_i1 - beta_i2, eps_it = u_it1 - u_it2.
Variants: "K3" (shift = 0), "K3low" (shift > 0: the third system is often cheaper, so H_t is rarer and f_0 smaller),
"K2prod" (systems 1 and 2 only), "twosided" (y_it = (z_it^+, z_it^-) with z_it = y_it1 - y_it2, the 1A model).
All valuations are nonnegative when base - shift >= h + hb.
"""
import numpy as np

C4 = (1 + np.sqrt(3.0)) ** 2


def draw_game(rng, model, n, T, ell=2.0, base=0.2, h=0.1, hb=0.0, shift=0.0):
    beta = rng.uniform(-hb, hb, size=(n, 3)) if hb > 0 else np.zeros((n, 3))
    G = rng.uniform(0.0, ell, size=(T, 3))
    G[:, 2] -= shift
    A = base + G
    u = rng.uniform(-h, h, size=(T, n, 3))
    y = A[:, None, :] + beta[None, :, :] + u
    if model in ("K3", "K3low"):
        return y
    if model == "K2prod":
        return y[:, :, :2].copy()
    if model == "twosided":
        z = y[:, :, 0] - y[:, :, 1]
        return np.stack([np.maximum(z, 0), np.maximum(-z, 0)], axis=2)
    raise ValueError(model)


def constants(model, ell=2.0, base=0.2, h=0.1, hb=0.0, shift=0.0, omega=2.0):
    """Explicit constants of Assumption 4 (ass:general) for the active pair (1, 2) of the model, and the floor's constants.

    f_1 = 1/ell (the peak of the triangular density of G_1 - G_2). sigma_0^2 = sigma_1^2 = 2 h^2/3. b_max = 2 hb.
    a_f = b_max + 2 sigma_1 sqrt(2 C_4) (the least a_f that (G5) allows). f_0 = min over |a| <= a_f of the density at
    a of a_t on the state event {A_3 > min(A_1, A_2) + 2 ebar} (contained in H_t, as in the Example), ebar = h + hb;
    for K = 2 and the two-sided model H_t is the whole space and f_0 = (ell - a_f)/ell^2."""
    s2 = 2 * h * h / 3
    s = np.sqrt(s2)
    bmax = 2 * hb
    af = bmax + 2 * s * np.sqrt(2 * C4)
    f1 = 1.0 / ell
    ebar = h + hb
    if af >= ell:
        f0 = 0.0
    elif model in ("K3", "K3low"):
        x = np.linspace(-ell, 2 * ell, 300001)
        g = lambda t: ((t >= 0) & (t <= ell)) / ell

        def phi(a):
            m = np.minimum(x, x + a)
            p3 = np.clip((ell - (m + 2 * ebar + shift)) / ell, 0.0, 1.0)
            return np.trapezoid(g(x) * g(x + a) * p3, x)
        f0 = min(phi(a) for a in np.linspace(-af, af, 81))
    else:
        f0 = (ell - af) / ell ** 2
    if model == "twosided":
        ymax = ell + 2 * ebar
    else:
        ymax = base + ell + ebar
    c = f0 * s2 / 8
    c5 = 3 * f0 ** 2 / (16 * f1 * C4 ** 0.75)
    c6 = c5 * s / 8
    return dict(model=model, ell=ell, base=base, h=h, hb=hb, shift=shift, omega=omega, sigma0=s, sigma1=s,
                mu4max=3.0, C4=C4, bmax=bmax, a_f=af, f0=f0, f1=f1, ymax=ymax, c=c, c5=c5, c6=c6,
                floor_coef=c / (omega * ymax))


def T_needed(cst, n, delta, bounded=True):
    """The least T that Steps 5 and 6 of the proof of Theorem 11 (thm:gen-floor) ask for:
    c_6 T/n >= 2.5 sqrt(n) + ln(4n/delta), and, without bounded valuations, T >= 4 n m_2/delta (m_2 = ymax^2 here)."""
    if cst["c6"] <= 0:
        return np.inf
    t5 = n * (2.5 * np.sqrt(n) + np.log(4 * n / delta)) / cst["c6"]
    if bounded:
        return t5
    return max(t5, 4 * n * cst["ymax"] ** 2 / delta)
