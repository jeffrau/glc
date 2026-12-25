"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods (2006), Chapter 4.

Series, in powers of μ (disordered phase) or λ (ordered phase) unless noted:
  energy, dual     E0/N, Eq. (4.15). By duality (4.18) both phases have the same coefficients.
  E1 ... E7        Table 4.2, energy of an open chain of n sites, in powers of x = μ²/4
  M                Eq. (4.21), magnetization, in powers of x = λ²/4
  M1 ... M5        Table 4.4, magnetization of an open chain, in powers of x
  chi1 ... chi5    Table 4.5, its susceptibility, in powers of x
  reduced_...      the part of the open chain that no shorter chain contains
  susceptibility   Table 4.6
  hop21 ...        Tables 4.8 and 4.11, coefficient of cos(2kx) cos(ky) in ε(k), and so on
  cos0 ... cos4    Eq. (4.43), coefficient of cosⁿ k in ε(k) for the chain. Its μ⁴ terms in cos0 and
                   cos2 have the wrong sign: the exact Eq. (4.44) gives (-1 + 6 cos²k - 5 cos⁴k)/4.
Table 4.7, [p/q] Padé approximants to d ln χ/dx, where x is λ² or μ:
  positionp_q      its pole x_c nearest the exact transition at 1
  residuep_q       the residue there, which is minus the critical exponent γ
Figs. 4.6 and 4.7, ε(k)/Γ. Here x is the distance along the path in units of π:
  sc_hi            simple cubic, μ = 0.15, from the disordered phase
  sc_lo, sq_lo     simple cubic, μ = 0.25, and square, μ = 0.4, from the ordered phase.
The book does not say how it continues the last two beyond the reach of the plain sum. They
use a continuation chosen here and are not graded.
"""
import csv
import json
import re
from fractions import Fraction
from math import comb
import numpy as np
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def numbers(coefficients):
    """Exact fractions are stored as strings."""
    return [Fraction(c) if isinstance(c, str) else c for c in coefficients]

series = {}

# The Hamiltonians have a constant 1 for each site or bond, which GLC was not given.
series["chain", "energy"] = numbers(result["E"]["infinite"])
series["ordered", "dual"] = result["E ordered"]
for energy in series.values():
    energy[0] += 1

series["ordered", "susceptibility"] = result["chi"]["infinite"]
series["chain", "susceptibility"] = result["chi disordered"]

def in_x(coefficients):
    """Coefficients of x = μ²/4 or λ²/4 from those of μ or λ."""
    return [4**n * c for n, c in enumerate(numbers(coefficients)[::2])]

series["ordered", "M"] = in_x(result["M"]["infinite"])
for name, model in [("E", "chain"), ("M", "ordered"), ("chi", "ordered")]:
    shorter = shortest = [0]*7
    for n in range(1, len(result[name])):
        total = in_x(result[name][str(n)])
        if name == "E":
            total[0] += n
        series[model, f"{name}{n}"] = total
        # n sites in a row contain two rows of n-1, which share a row of n-2.
        series[model, f"reduced_{name}{n}"] = [a - 2*b + c for a, b, c in zip(total, shorter, shortest)]
        shorter, shortest = total, shorter

# ε(k) = Σ_r t_r cos(k·r). The signs of the nonzero components of r give equal t_r, so the
# coefficient of cos(a kx) cos(b ky) is t_(a,b) times 2 for each nonzero component.
hopping = {name: [(r, numbers(t)) for r, t in amplitudes]
           for name, amplitudes in result["hopping"].items()}
for name in ("chain", "sq", "sc", "sq_ordered", "sc_ordered"):
    for r, t in hopping[name]:
        if min(r) >= 0:
            factor = 2**sum(component > 0 for component in r)
            series[name, "hop" + "".join(map(str, r))] = [factor*c for c in t]

# cos(rk) as a polynomial in cos k, one row for each r. Eq. (4.43) goes to μ⁴.
chebyshev = [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [-1, 0, 2, 0, 0], [0, -3, 0, 4, 0], [1, 0, -8, 0, 8]]
for j in range(5):
    series["chain", f"cos{j}"] = [sum(chebyshev[r][j]*series["chain", f"hop{r}"][n] for r in range(5))
                                  for n in range(5)]

def pade(c, p, q):
    """Numerator of degree p and denominator of degree q for the power series c."""
    equations = [[c[i-j] if i >= j else 0 for j in range(1, q+1)] for i in range(p+1, p+q+1)]
    denominator = np.r_[1, np.linalg.solve(equations, -np.array(c[p+1:p+q+1]))]
    return Polynomial(np.convolve(denominator, c)[:p+1]), Polynomial(denominator)

# Table 4.7: the series of d ln χ/dx. In the ordered phase χ starts at x = λ², which would add
# a pole at x = 0. That factor is divided out first. The book does not mention it. The choice is
# inferred, and with it all twelve values agree.
log_derivative = {}
for phase, chi in [("ordered", result["chi"]["infinite"][2::2]), ("chain", result["chi disordered"])]:
    d = log_derivative[phase] = []
    for n in range(len(chi) - 1):
        d.append(((n+1)*chi[n+1] - sum(chi[n-i]*d[i] for i in range(n))) / chi[0])

def pole(phase, p, q):
    """Position and residue of the real positive pole nearest to 1."""
    numerator, denominator = pade(log_derivative[phase], p, q)
    x = min((z.real for z in denominator.roots() if z.imag == 0 and z.real > 0), key=lambda x: abs(x - 1))
    return {"position": x, "residue": numerator(x)/denominator.deriv()(x)}

# Figs. 4.6 and 4.7: corners of the paths, in units of π.
paths = {"sc": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [0, 0, 0]],
         "sq": [[1, 0], [1, 1], [0, 0], [1, 0], [0.5, 0.5]]}

def dispersion(name, path, x):
    """Series of ε(k) at the distance x along the path."""
    corners = np.array(paths[path], dtype=float)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(corners, axis=0), axis=1))]
    k = [np.pi*np.interp(x, distance, component) for component in corners.T]
    r, t = (np.array(column) for column in zip(*hopping[name]))
    return np.cos(r @ k) @ t

def sc_lo(x):
    """Median of the Padé approximants to ε and ε² in λ² without a pole between 0 and 1/μ²."""
    mu = 0.25
    energy = dispersion("sc_ordered", "sc", x)[::2]  # through λ¹⁶
    estimates = []
    for c, root in [(energy, 1), (np.convolve(energy, energy)[:9], 2)]:
        for q in (3, 4, 5, 6):
            numerator, denominator = pade(c, 8-q, q)
            if not any(z.imag == 0 and 0 < z.real <= 1/mu**2 for z in denominator.roots()):
                value = numerator(1/mu**2)/denominator(1/mu**2)
                if value > 0:
                    estimates.append(value**(1/root))
    return mu*np.median(estimates)  # from units of J to units of Γ

def sq_lo(x):
    """Sum in the variable w with λ² = 4 x0 w/(1-w)², which maps a cut λ² < -x0 to |w| = 1."""
    mu = 0.4
    gap = dispersion("sq_ordered", "sq", 1 + 2**0.5)[::2]  # at k = 0, through λ¹⁸
    x0 = -gap[8]/gap[9]  # from the last ratio of the gap series
    u = np.sqrt(1 + 1/(mu**2*x0))
    w = (u - 1)/(u + 1)
    # λ²ʲ in powers of w, through w⁹
    powers = [1] + [(4*x0)**j * sum(comb(i+j-1, i-j)*w**i for i in range(j, 10)) for j in range(1, 10)]
    return mu * dispersion("sq_ordered", "sq", x)[::2] @ powers

def sc_hi(x):
    return dispersion("sc_long", "sc", x) @ 0.15**np.arange(10)

curves = {"sc_hi": sc_hi, "sc_lo": sc_lo, "sq_lo": sq_lo}

for row in reference:
    name = row["observable"]
    fit = re.fullmatch(r"(position|residue)(\d+)_(\d+)", name)
    if name in curves:
        calculated = float(curves[name](float(row["x"])))
    elif fit:
        calculated = float(pole(row["model"], int(fit[2]), int(fit[3]))[fit[1]])
    else:
        calculated = series[row["model"], name][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    if name in ("sc_lo", "sq_lo"):
        status = "ungraded"
    else:
        status = "match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch"
    row.update(actual=calculated, residual=residual, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row["status"] for row in reference if row["status"] != "ungraded"]
print(graded.count("match"), "of", len(graded), "agree")
for name in ("sc_lo", "sq_lo"):
    errors = [abs(row["residual"]) for row in reference if row["observable"] == name]
    print(f"{name}: mean distance {np.mean(errors):.5f} from the curve in the book, largest {max(errors):.5f}")
