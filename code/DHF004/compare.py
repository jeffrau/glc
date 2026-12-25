"""Compare with Zheng Weihong, Phys. Rev. B 55, 12267 (1997), Tables I-IV.

dimer_bilayer_1, Table I, powers of 1/y, energies in units of J2:
    energy per site, chi (response to the staggered field), gap m = Δ(π,π), velocity2 = 2CD.
bilayer_0 to 3, Table II, y = 0.5, 1, 1.5 and 2.5, powers of x, energies in units of J1:
    energy per site, observable (staggered magnetization M), chi_perp, gap m = Δ(0,0,0),
    velocity squared = 2CD.
bilayer_1, Table III: t(n,m,p) is the coefficient of
    cos(p kz) [cos(m kx) cos(n ky) + cos(n kx) cos(m ky)]/2 in the spin-wave energy Δ(k).
grid_layer, Table IV, powers of β = J2/kT, where "coupling^m" is the term in (J1/J2)ᵐ:
    Tchi is T χ. C is the heat capacity. The table leaves out a factor β² of C, so its
    entry (m,n) has power n + 2 here.
C and D come from Δ = C + D k² near the minimum, Eq. (4).

The largest differences from the paper are in the energy and M at x¹⁰ for y = 1.5 and 2.5, up to
2e-6. The lower orders agree to about 1e-10, and so do all orders at y = 0.5 and 1. The printed
values are probably wrong. In Table I, chi differs from the power 8 on by up to 4e-8 of its
value, while the energy and the gap agree. The other differences are a few units in the last digits.
"""
import csv
import json
from collections import defaultdict
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = defaultdict(lambda: np.zeros(12))  # A harmonic without any hopping stays zero.

# Table I. The second derivative is 2D.
dimer = result["dimer_bilayer_1"]
for name in ("energy", "chi", "gap"):
    series["dimer_bilayer_1", name] = dimer[name]
series["dimer_bilayer_1", "velocity2"] = np.convolve(dimer["gap"], dimer["curvature"])

for i in range(4):
    model, data = f"bilayer_{i}", result[f"bilayer_{i}"]
    series[model, "energy"] = data["energy"]
    series[model, "observable"] = data["M"]
    series[model, "chi_perp"] = data["chi_perp"]
    # A harmonic of Table III collects the hopping to all sites related by symmetry.
    C = D = 0
    for x, y, layer, t in data["hopping"]:
        n, m = sorted((abs(x), abs(y)), reverse=True)
        series[model, f"t({n},{m},{layer})"][:len(t)] += t
        C = C + np.array(t)
        # cos(k·r) has the term -(k·r)²/2, which averages to -k² r²/4 over directions.
        D = D - (x*x + y*y)/4 * np.array(t)
    series[model, "gap"] = C
    series[model, "velocity squared"] = 2*np.convolve(C, D)

# Table IV. Fit the polynomial in J1 at each power of β.
for name in ("C", "Tchi"):
    for n in range(11 if name == "C" else 10):
        samples = [(s["J1"], s[name][n]) for s in result["grid_layer"] if len(s[name]) > n]
        J1, values = np.transpose(samples)
        for m, a in enumerate(np.polynomial.polynomial.polyfit(J1, values, n)):
            series["grid_layer", f"{name} coupling^{m}"][n] = a

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
