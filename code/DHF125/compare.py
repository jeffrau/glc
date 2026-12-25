"""Compare with Collins, Hamer and Zheng, Phys. Rev. B 74, 144414 (2006).

Eq. (30)  ground-state energy per site, -3/8 - 3λ²/64 - 3λ³/256
Eq. (34)  energy of one triplet, ε(K) = 1 - (λ/2) cos K - (λ²/8) cos K (2 + cos K)
Eqs. (36), (37)  its mass m = (2/λ)(1 + λ) and velocity c = λ/2 - 3λ²/8, defined by
    ε = √(m²c⁴ + K²c²) at small K
Eq. (75)  amplitude of one triplet in the structure factor S(K) = |Ω(K)|² per dimer,
    Ω = i sin(K/4) [1 + (λ/4) cos K + (λ²/64)(-11 - 8 cos K + 5 cos 2K)] + i cos(K/4) (λ²/8) sin K
Eqs. (60), (61)  energies of the singlet and triplet bound states and the edge of the continuum,
    2 - (λ/2)[1 + cos²(K/2)],  2 - (λ/4)[1 + 4 cos²(K/2)],  2 - λ cos(K/2)
Eq. (79)  weight of the triplet bound state, (λ²/2) sin⁶(K/4) [1 - 4 cos²(K/2)]

The reference file has the last four evaluated at K/2π = 0.45, 0.475 and 0.5.

Three values disagree. Eq. (34) itself gives m = (2/λ)(1 - λ) and c² = λ/2 + λ²/4, as GLC
does. The square of the printed c starts with λ²/4, so the λ² terms of c² agree by accident.
In Eq. (75) GLC finds -4 cos K where the paper has -8 cos K. The authors note this
themselves: Eq. (76) quotes -4 cos K from the dimer series of Zheng et al., with a factor
printed as λ²/6 that should be λ²/64.
"""
import csv
import json
import numpy as np
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# ε(K) = Σ_n h_n cos(nK), where hops to the left and right add up.
h = np.array(result["hopping"])
h[1:] *= 2
n = np.arange(len(h))

# At small K, ε = mc² + K²/2m. So mc² is the gap and 1/m the curvature, which starts at λ.
gap = h.sum(axis=0)
curvature = -(n**2) @ h
velocity_squared = np.convolve(gap, curvature)  # c² = mc² / m
# λm/2 = (λ/2) / (k1 λ + k2 λ² + ...)
k1, k2 = curvature[1:3]
mass = [1/(2*k1), -k2/(2*k1**2)]

# Ω = √S as a series in λ. S per dimer is twice GLC's weight per spin.
K = 2*np.pi*np.array(result["momenta"])[:, 0]
S = 2*np.array(result["weight"]).T
Omega0 = np.sqrt(S[0])
Omega1 = S[1]/(2*Omega0)
Omega2 = (S[2] - Omega1**2)/(2*Omega0)
# Ω/sin(K/4) is a combination of these four functions.
waves = np.array([np.ones(len(K)), np.cos(K), np.cos(2*K), np.sin(K)/np.tan(K/4)]).T
amplitude, *_ = np.linalg.lstsq(waves, (np.array([Omega0, Omega1, Omega2])/np.sin(K/4)).T, rcond=None)

series = {
    ("Eq30", "energy"): result["energy"],
    ("Eq34", "cos0"): h[0],
    ("Eq34", "cos1"): h[1],
    ("Eq34", "cos2"): h[2],
    ("Eq36", "lambda_m_over_two"): mass,
    ("Eq37", "c_squared"): velocity_squared,
    ("Eq75", "leading"): amplitude[0],
    ("Eq75", "constant"): amplitude[0],
    ("Eq75", "cos1"): amplitude[1],
    ("Eq75", "cos2"): amplitude[2],
    ("Eq75", "sine"): amplitude[3],
}
for k, pair in result["pairs"].items():  # k = K/2π
    bound = {state["multiplicity"]: state for state in pair["bound"]}
    series["Eq60", f"singlet {k}"] = bound[1]["energy"]
    series["Eq60", f"triplet {k}"] = bound[3]["energy"]
    series["Eq61", f"edge {k}"] = [2, pair["continuum"][0][0]]
    series["Eq79", f"weight {k}"] = 2*np.array(bound[3]["weight"])  # per dimer

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
