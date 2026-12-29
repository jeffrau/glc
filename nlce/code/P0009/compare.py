"""Khatami and Rigol, Phys. Rev. A 86, 023633 (2012), Figs. 1(b), 4 and 7.

Specific heat per site, k_B = 1. Thin and thick lines end at eight and nine sites.
Compare six-term Euler sums (beginning at S₂ or S₃), a five-term tail for the thin
lines in the inset, and adaptive van Wijngaarden sums beginning at S₃. Only the
six-term sums in the inset have an assigned prescription.

Fig. 4 uses three Wynn cycles on the density and on its grand-canonical
number response separately. At μ = U/2 the constant density sequence is a
particle-hole symmetry check. The epsilon algorithm would divide by zero.
For comparison we also differentiate the Wynn density. The caption does
not specify which operation came first. This second prescription is ungraded.

Fig. 7 also tests Eq. (7) applied to the attractive model with K = H - μN.
At fixed density the heat per site is c - b²/v, with c = β² Var(K)/L,
b = β Cov(K,N)/L and v = Var(N)/L. Replacing H by K cancels from the difference.
Fixed attractive density maps to fixed repulsive polarization. At fixed field
and half filling in the repulsive model the heat is c alone. Both choices give
the same answer at h = 0. The paper leaves the numerical resummation open.
Test three Wynn cycles both with K and with the centered energy X = K + hN
from Eq. (9), up to a constant. Shifting the energy by a multiple of N cancels
in Eq. (7) for exact averages. Transforming the three terms separately can
break that cancellation. The Fig. 7 plots use x = log₁₀(T/t).
"""
from decimal import Decimal, localcontext
from itertools import accumulate
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def van_wijngaarden(terms):
    """Sum the terms, averaging once more with each new term unless that average is larger."""
    averages, total = [terms[0]], terms[0]/2
    for term in terms[1:]:
        new = [term]
        for a in averages:
            new.append((new[-1] + a)/2)
        if abs(new[-1]) <= abs(new[-2]):
            total += new[-1]/2
            averages = new
        else:
            total += new[-1]
            averages = new[:-1]
    return total

def resum(terms, rule):
    if rule == "adaptive" or rule.endswith("Adaptive"):
        return sum(terms[:3]) + van_wijngaarden(terms[3:])
    if rule.endswith("Wynn"):
        return glc.wynn(partial_sums=list(accumulate(terms)), cycles=3)
    length = 5 if rule == "tail5" else 6
    return glc.euler(increments=terms, start=len(terms)-length)

def density_slope(n, chi):
    """Differentiate three Wynn cycles using d⟨N⟩/dμ = β Var(N) per site."""
    # Each entry carries its value and derivative. Extra digits protect
    # near cancellations in the differentiated reciprocal differences.
    with localcontext() as ctx:
        ctx.prec = 70
        density = list(accumulate(map(Decimal, n)))[-7:]
        response = list(accumulate(map(Decimal, chi)))[-7:]
        current = list(zip(density, response))
        previous = [(0, 0)] * 7
        for _ in range(6):
            following = []
            for i, ((a, da), (b, db)) in enumerate(zip(current, current[1:])):
                c, dc = previous[i+1]
                following.append((c + 1/(b-a), dc - (db-da)/(b-a)**2))
            previous, current = current, following
        return float(current[0][1])

def covariance(run, order, T, step):
    # b = -β d⟨N⟩/dβ per site at fixed μ. Eighth-order centered derivative.
    positions = {t: i for i, t in enumerate(run["T"])}
    def at(i):
        return positions[T/(1+i*step)]
    weights = [4/5, -1/5, 4/105, -1/280]
    return [sum(w*(n[at(-i)]-n[at(i)]) for i, w in enumerate(weights, 1))/step
            for n in run["N"][:order]]

def heat(c, b, v, shift, rule):
    # Shift K to X before resumming. The mean energy, covariance and variance
    # in the transformation enter only through these second cumulants.
    energy = [x + 2*shift*y + shift**2*z for x, y, z in zip(c, b, v)]
    mixed = [y + shift*z for y, z in zip(b, v)]
    variance = resum(v, rule)
    if variance <= 0:
        raise ValueError("Nonpositive number variance in Eq. (7)")
    return resum(energy, rule) - resum(mixed, rule)**2/variance

allowance = {(r["model"], r["power"], r["x"]): float(r["tolerance"])
             for r in reference if r["tolerance"]}
counts = {}
for row in reference:
    order = int(row["power"])
    model = row["model"]
    rule = row["observable"]
    T = float(row["temperature"])
    if rule in ("density", "center", "compressibility", "slope"):
        run = result[model]
        mu = float(row["x"])
        at = run["mu"].index(mu)
        column = "N" if rule in ("density", "center") else "chi"
        partial = list(accumulate(values[at] for values in run[column][:order]))
        if rule == "slope":
            n = [values[at] for values in run["N"][:order]]
            chi = [values[at] for values in run["chi"][:order]]
            calculated = density_slope(n, chi)
        elif rule == "center" and mu == run["center"]:
            calculated = partial[-1]
        else:
            calculated = glc.wynn(partial_sums=partial, cycles=3)
        step_change = 0
    else:
        run = result[f"nine_{model}" if not row["h"] and order == 9 else model]
        at = run["T"].index(T)
        c = [z[at] for z in run["Cv"][:order]]
        h = float(row["h"] or 0)
        if h == 0 or rule.startswith("field"):
            calculated = resum(c, rule)
            step_change = 0
        else:
            # N is conserved. T times the uniform number susceptibility is v.
            v = [T*z[at] for z in run["chi"][:order]]
            shift = h/T if rule == "centeredWynn" else 0
            b = covariance(run, order, T, 1/128)
            b_check = covariance(run, order, T, 1/64)
            calculated = heat(c, b, v, shift, rule)
            step_change = heat(c, b_check, v, shift, rule) - calculated
    source = float(row["source"])
    residual = calculated - source
    if row["h"] or rule in ("density", "center", "compressibility", "slope"):
        width = float(row["width"]) + 2e-9 + 2e-10*abs(source)
    else:
        width = allowance[model, row["power"], row["x"]]
    inside = abs(residual) <= width
    row.update(actual=calculated, residual=residual, status="ungraded", allowance=width,
               step_change=step_change, within_width=inside)
    if row["tolerance"]:
        row["status"] = "match" if inside else "mismatch"
    counts.setdefault((order, rule), []).append(inside)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
for (order, rule), decisions in sorted(counts.items()):
    print(order, "sites,", rule, sum(decisions), "of", len(decisions), "inside")
