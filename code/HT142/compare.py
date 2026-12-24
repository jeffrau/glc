"""Orain et al., Fig. 3 and Fig. S2. Conditional differences, no direct grades."""
import csv
import json
from fractions import Fraction as F
from hashlib import sha256
from math import factorial, log, prod
import numpy as np
from numpy.polynomial.polynomial import polyval as val, polyder as der, polyroots as roots

# Tables SI and SII, indexed by alpha. Entries are Ju, Jd, A, C, then B, theta'.
local = [(84, 49, 1.31, -2.6e-4), (73, 37, 1.06, -2.11e-5), (68, 37, 1.02, 1.92e-5)]
bulk = [(61, 19, 6.20, 8.3e-4, .28, -8), (58, 33, 6.28, 6.6e-4, .35, -8),
        (60, 21, 6.24, 8.7e-4, .24, -10.5)]
H = 2 * .6717138 * 7  # Zeeman energy in kelvin
with open("reference.csv", newline="") as file:
    samples = sorted(csv.DictReader(file), key=lambda r: (r["panel"], r["alpha"], int(r["x_pixel"])))
keys = [(r["panel"], r["alpha"], int(r["x_pixel"])) for r in samples]
if sha256(json.dumps(keys).encode()).hexdigest() != "1b475170a2e863011973302a71ad49e566cf1606b8878a41d52f6c4d0411a947":
    raise ValueError("Check panel names, alpha, missing or repeated columns")
with open("result.json") as file:
    grid = {tuple(map(int, key.split(","))): v for key, v in json.load(file).items()}

def ratio(j, k):
    return F(j*k, (j+k)**2)

def interpolate(j, k):
    # A beta^n h^m coefficient has exchange degree n-m. Exchanging triangles
    # leaves it invariant. After division by (Ju+Jd)^(n-m) it depends only on ratio().
    result = {}
    for i, m in enumerate((0, 2, 4)):
        coeff = [F(0)] * 13
        for n in range(m, 13):
            d = n - m
            points = {ratio(x, y): F(v[i][n]) / (x+y)**d for (x, y), v in sorted(grid.items())}
            if len(points) != 7:
                raise ValueError("Seven distinct ratios required")
            basis = list(points)[:d//2 + 1]
            def poly(z):
                return sum(points[x] * prod((z-y)/(x-y) for y in basis if y != x) for x in basis)
            if any(poly(x) != v for x, v in points.items()):
                raise ValueError("Inconsistent exchange coefficients")
            coeff[n] = (j+k)**d * poly(ratio(j, k)) / factorial(m)
        result[m] = coeff
    return result

def entropy(c, h, J):
    # Eliminate beta*J between entropy and -e/J by triangular substitution.
    L = np.array([sum(np.longdouble(v[n])*np.longdouble(h)**m for m, v in c.items())
                  / np.longdouble(J)**n for n in range(13)])
    L[0] = np.log(np.longdouble(2))
    energy = np.arange(1, 13)*L[1:]
    res = L*(1-np.arange(13))
    s = [res[0], 0]
    q = energy
    for n in range(2, 13):
        q = np.convolve(q, energy)[:13]
        s.append(res[n]/q[n])
        res[n:] -= s[n]*q[n:]
    return np.array(s)

def regular(s, a, d):
    # Ref. 3, u=e/e0. Gapped G=ds/du+s/(1-u) loses one power by differentiation.
    z = s*np.longdouble(d)**np.arange(13)
    if not a:
        return np.array(der(z)+np.cumsum(z)[:-1], float)
    # Gapless G=s^(1+1/a)/(1-u).
    p = 1+1/a
    q = [z[0]**p]
    for n in range(1, 13):
        q.append(sum(((p+1)*j-n)*z[j]*q[n-j] for j in range(1, n+1))/(n*z[0]))
    return np.array(np.cumsum(q), float)

def pade(c, m):
    n = len(c)-1-m
    if not n:
        return c, np.ones(1)
    matrix = [[c[i-j] if i >= j else 0 for j in range(1, n+1)] for i in range(m+1, len(c))]
    q = np.r_[1., np.linalg.solve(matrix, -c[m+1:])]
    return np.convolve(c, q)[:m+1], q

def values(pair, u):
    p, q = pair
    return val(u, p)/val(u, q)

def physical(pair, a):
    p, q = pair
    for b in (p, q):
        if any(abs(x.imag) < 1e-7 and 0 < x.real <= 1 for x in roots(b)):
            return False
    # Screen for concavity including the low-energy endpoint.
    u = np.r_[np.linspace(0, .99, 100), .999, .9999, 1.]
    G = values(pair, u)
    Gp = (val(u, der(p))-G*val(u, der(q)))/val(u, q)
    if not a:
        return np.all((1-u)*Gp-G < 0)
    Gpp = (val(u, der(p, 2))-G*val(u, der(q, 2))-2*Gp*val(u, der(q)))/val(u, q)
    return np.all((1-u)*G*((1-u)*Gpp-2*Gp)-(G-(1-u)*Gp)**2/(a+1) < 0)

def family(s, a, d):
    c = regular(s, a, d)
    out = {}
    for m in range(len(c)):
        try:
            pair = pade(c, m)
        except np.linalg.LinAlgError:
            continue
        if physical(pair, a):
            out[m] = pair
    return out

def score(f):
    # Compare regularized entropies with each other, independently of any figure.
    if len(f) < 2:
        return [0., 0., 0.]
    t = np.log([values(g, np.array([.90, .95, .99, 1.])) for g in f.values()])
    x = np.mean((t[:, None, :]-t[None, :, :])**2, axis=2)
    return [np.triu(1/(1+x/z**2), 1).sum() for z in (.01, .005, .02)]

nodes, weights = np.polynomial.legendre.leggauss(40)

def thermo(pair, a, D, t):
    # Solve ds/de=1/T in w=-ln(1-u). D=|e0| in kelvin.
    p, q = pair
    def state(w):
        y = np.exp(-w)
        u = 1-y
        g = values(pair, u)
        if a:
            b = a/(a+1)
            s = (g*y)**b
            gp = (val(u, der(p))-g*val(u, der(q)))/val(u, q)
            return b*s*(1/y-gp/g), s
        z = w[:, None]*((nodes+1)/2)
        integral = log(2)+w*(values(pair, -np.expm1(-z)) @ weights)/2
        return integral-g, y*integral

    lo = np.zeros_like(t)
    hi = lo+2
    for _ in range(8):
        small = state(hi)[0] < D/t
        if not any(small):
            break
        hi[small] *= 2
    if not np.all(state(hi)[0] >= D/t):
        raise ValueError("Temperature outside bracket")
    for _ in range(49):
        mid = (lo+hi)/2
        small = state(mid)[0] < D/t
        lo = np.where(small, mid, lo)
        hi = np.where(small, hi, mid)
    return D*np.expm1(-mid)-t*state(mid)[1]

def response(c, a, J, d, t, dh=.01):
    # Same degrees and e0 on either side. M=-df/dH and T*chi tends to 0.375.
    left, right = [family(entropy(c, h, J), a, d) for h in (H-dh, H+dh)]
    curves = []
    for m in sorted(left.keys() & right.keys()):
        diff = thermo(right[m], a, d*J, t)-thermo(left[m], a, d*J, t)
        curves.append(-1.5*diff/(2*dh*H))
    if not curves or not np.all(np.isfinite(curves)):
        raise ValueError("No finite common family")
    return np.array(curves)

def scaled(t, chi, setting, panel, sign=1):
    A, C, *other = setting[2:]
    y = A*chi+C
    if other:
        B, theta = other
        h = H*1.7/2
        x = h/(t+sign*theta)  # prose uses +, Eq. (3) uses -
        y = y+B*.375*1.7**2*(2*np.sinh(x)/(1+2*np.cosh(x)))/h
        if panel == "S2":
            y = y*np.sqrt(t)
    return y

rows = []
for label, settings in [("local", local), ("bulk", bulk)]:
    for a, setting in enumerate(settings):
        j, k = setting[:2]
        J = (j+k)/2
        c = interpolate(j, k)
        s = entropy(c, 0., J)
        steps = np.arange(2100, 2501)/5000
        d, tight, loose = steps[np.argmax([score(family(s, a, z)) for z in steps], axis=0)]
        print(label, a, "ground energy / mean J at 1%, 0.5%, 2%", -d, -tight, -loose)
        if not a:
            for h in (0., H):
                gaps = [d*J/values(g, 1.) for g in family(entropy(c, h, J), a, d).values()]
                print("h (K)", h, "gap (K), min/median/max", min(gaps), np.median(gaps), max(gaps))
        for panel in (["Fig3"] if label == "local" else ["inset", "S2"]):
            refs = [r for r in samples if r["panel"] == panel and int(r["alpha"]) == a]
            if not refs:
                continue
            t, y, tol = [np.array([float(r[key]) for r in refs])
                         for key in ("temperature_K", "paper", "allowance")]
            if not np.all(np.isfinite([t, y, tol])) or min(tol) <= 0 or min(t) <= 0:
                raise ValueError("Invalid curve coordinates")
            family_y = scaled(t, response(c, a, J, d, t), setting, panel)
            median = np.median(family_y, axis=0)
            delta = median-y
            fields = dict(calculated=median, difference=delta, low=family_y.min(axis=0),
                          high=family_y.max(axis=0), pixels=delta/tol*(2.5 if panel == "Fig3" else 4))
            for key, z in [("d_minus_002", d-.002), ("d_plus_002", d+.002),
                           ("tight_score", tight), ("loose_score", loose)]:
                fields[key] = scaled(t, np.median(response(c, a, J, z, t), axis=0), setting, panel)
            if label == "bulk":
                eq3 = scaled(t, np.median(response(c, a, J, d, t), axis=0), setting, panel, -1)
                fields.update(eq3=eq3, eq3_difference=eq3-y)
                print(panel, a, "Eq. (3) inside", sum(abs(eq3-y) <= tol), "/", len(t))
            print(panel, a, "inside", sum(abs(delta) <= tol), "/", len(t))
            for i, r in enumerate(refs):
                rows.append(dict(r, trace=panel+str(a), d=d, approximants=len(family_y),
                                 **{key: v[i] for key, v in fields.items()}))

with open("curve.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=[*rows[0], "eq3", "eq3_difference"])
    writer.writeheader()
    writer.writerows(rows)
