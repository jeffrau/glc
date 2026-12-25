"""Compare with Hemmatiyan et al., J. Phys.: Condens. Matter 27, 155601 (2015).

The paper writes its series in λ̄ = λ/4. The reference values are coefficients of λⁿ at Δ = 1.
  Eq. (16)            energy per spin of the chain, square and cubic lattice
  Eq. (18)            energy per spin of n-leg ladders with η = η' = 1 and x = J'/J
  Eqs. (21), B.1, B.2 energy of the transverse triplet at ηx = ηy = 1, in one, two, three
                      dimensions. "cos 210 z^1" is the coefficient of ηz cos(2kx + ky),
                      with 0 for a harmonic that the paper leaves out.
  Eqs. (22)-(25)      its gap at k = (π, π, π), printed separately
  Eqs. C.1-C.6        correlations of neighbouring τ spins (edge) and of s and τ (local),
                      evaluated at η = (1, 1/2, 1/4)
  Tables 1 and 3      sums of the energy series for the chain
The first term of Eq. C.3 is printed with ηx. The reference value uses ηz, which the symmetry
between C.1, C.2 and C.3 and also Eq. (35) require.

The values that disagree come from these errors in the paper:
  Eq. (16)         lacks -λ⁴ Σ η⁴/1024 for each square of the lattice. This is the process in which
                   two opposite bonds of a square act first. Eqs. C.1-C.3 are derivatives of (16)
                   and inherit it.
  Eq. (18)         lacks the same process. It also lacks a factor x³ in the cubic rung term, and
                   its x⁴ term counts n-1 instead of n-2 pairs of adjacent rungs.
  Eqs. C.4-C.6     have the wrong sign at order λ̄³, as the derivative of (16) by J0 shows.
  Eq. B.2          defines a₂ with cos 3k. It must be cos 2k.
  Eqs. (22), (24)  differ at order λ̄² from Eqs. (21) and B.2 at k = π.
  Eqs. (21)-(25), B.1, B.2 also have wrong coefficients at order λ̄³. At ηz = 1 the model is
                   that of Joshi et al., Phys. Rev. B 91, 094404 (2015), with κ = 1 and K = J/2.
                   Their Eq. (94) gives the same bands as GLC.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

energy = {name: np.array(c) for name, c in result["energy"].items()}
series = {("dimer", "energy"): energy["1D XY"]}
for name, c in energy.items():
    if name.startswith("ladder"):
        series[name, "energy"] = c
for name, c in result["correlation"].items():
    series[name[:2], name[3:]] = c

# Turning every second site by π about an axis reverses the sign of two of the η. The energy
# is therefore A₂ Σ η² at order λ², A₃ ηx ηy ηz at λ³, and A₄ Σ η⁴ + B₄ Σ η² η'² at λ⁴.
for d in "1D", "2D", "3D":
    xy, iso = energy[f"{d} XY"], energy[f"{d} Heisenberg"][:5]
    series[d, "E sum eta^2"] = xy/2  # η = (1,1,0) gives 2A₂.
    series[d, "E xyz"] = iso         # η = (1,1,1) gives A₃.
    # At λ⁴, η = (1,1,0) gives 2A₄ + B₄ and η = (1,1,1) gives 3A₄ + 3B₄.
    series[d, "E sum eta^4"] = xy - iso/3
    series[d, "E sum eta^2 eta'^2"] = 2*iso/3 - xy

# Triplet energy ω(k) = Σ_r t(r) exp(ik·r), with t(r) = Σ_p t_p(r) ηzᵖ.
eta_z = [0, 0.5, 0.75, 1]
powers = np.vander(eta_z, increasing=True)
for d, dispersion, gap in [("1D", "Eq. 21", "Eq. 22"), ("2D", "Eq. B1", "Eq. 23"),
                           ("3D", "Eq. B2", "Eqs. 24-25")]:
    hopping = [{tuple(r): np.array(c) for r, c in result["hopping"][f"{d} {z}"]} for z in eta_z]
    total = 0
    for r in set().union(*hopping):
        t = np.linalg.solve(powers, [h.get(r, np.zeros(4)) for h in hopping])
        total += (-1)**sum(r) * t
        for p in range(4):
            # The terms r and -r make one cosine.
            series[dispersion, "cos {}{}{} z^{}".format(*r, p)] = (2 if any(r) else 1)*t[p]
    for p in range(4):
        series[gap, f"gap z^{p}"] = total[p]

for row in reference:
    n = int(row["power"])
    if row["model"].startswith("Table"):
        # The tables print sums through λⁿ. Table 1 has η = (1,1,0) and Table 3 has (1,1,1).
        c = energy["1D XY" if row["model"] == "Table I" else "1D Heisenberg"]
        lam = float(row["observable"].split("=")[1])
        calculated = sum(c[k]*lam**k for k in range(n + 1))
    else:
        calculated = series[row["model"], row["observable"]][n]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
