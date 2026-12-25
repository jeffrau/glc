"""Compare with Piekarewicz and Shepard, Phys. Rev. B 58, 9326 (1998).

  energy  coefficient of λⁿ in the ground-state energy per site, Eq. (24) and Table II
  gap     coefficient of λⁿ in the lowest triplet energy, Eq. (25) and Table II
  cos x   Δ_x⁽ⁿ⁾ in the triplet dispersion, Eq. (20), Tables I and III,
              Δ⁽ⁿ⁾(k) = Σ_x Δ_x⁽ⁿ⁾ cos(kx),
where x counts rungs in the rung basis and plaquettes in the plaquette basis.
GLC gives the energy and the gap directly, and the dispersion as hopping amplitudes.

The plaquette energies at λ¹⁰ and λ¹¹ differ from Table II by 8 and 10 units in the ninth decimal.
The table rounds to the eighth, which allows 5. Open ladders, the paper's own method, give the same
as the infinite one. The Padé approximants of Table IV at λ = 1 are printed for the series of GLC
and for the printed one.
"""
import csv
import json
from fractions import Fraction
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    series, observable, n = result[row["model"]], row["observable"], int(row["power"])
    if observable in ("energy", "gap"):
        calculated = series[observable][n]
    else:
        # Hopping by x and by -x together make the cosine.
        x = int(observable[-1])
        calculated = sum(t[n] for shift, t in series["hopping"] if abs(shift) == x)
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
energy = result["plaquette"]["energy"]
bulk = [(b - a)/4 for a, b in zip(result["open"]["5"], result["open"]["6"])]  # four spins each
print(f"open ladders: largest difference {max(abs(a - b) for a, b in zip(bulk, energy)):.0e}")

printed = [float(Fraction(row["source"])) for row in reference
           if row["model"] == "plaquette" and row["observable"] == "energy"]
print(f"sum of the series      GLC {sum(energy):.8f}  printed terms {sum(printed):.8f}  Table II/IV -0.577929")
for (m, n), table in {(5, 5): -0.577990, (6, 5): -0.578088, (5, 6): -0.577751}.items():
    values = [glc.pade(series, m, n).evaluate(1) for series in (energy, printed)]
    print(f"Padé [{m},{n}]  GLC {values[0]:.6f}  printed terms {values[1]:.6f}  Table IV {table:.6f}")
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
