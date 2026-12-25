"""Compare with Batchelor, Guan and Oelkers, Phys. Rev. B 70, 184408 (2004), Eqs. (6)-(12).

The free energy per site is
    -f/T = ln C0 + C1 (J/T) + C2 (J/T)² + C3 (J/T)³,
    C1 = 2A₊,  C2 = 3A₊(1 - 2A₊) + 3A₋,  C3 = (10/3)A₊(1 - (27/5)A₊ + 8A₊²) + 8A₋(1 - 3A₊).
reference.csv holds these coefficients at D = 1, E = 1/4, h = 1/2 and T = 1 or 2, with C0, A₊
and A₋ as printed in Eqs. (8) and (10) for a field along z and in Eq. (12) for a field along x.
The tolerances allow for rounding errors in the powers of J extracted here.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

temperatures = [1, 2]
series = {}
for field, run in result.items():
    for T, log_Z in zip(temperatures, np.transpose(run["log Z"])):
        # The polynomial through all values of J. The coefficient of (J/T)ⁿ is Tⁿ times that of Jⁿ.
        polynomial = np.polynomial.Polynomial.fit(run["J"], log_Z, len(log_Z) - 1).convert()
        series[f"{field},{T}"] = polynomial.coef[:4] * T**np.arange(4)

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# The printed Eq. (12) disagrees. It does not follow from the energies -μ_i in Eq. (11),
#     μ₁, μ₃ = (D - E ± h')/2,  μ₂ = E,  h' = √((D + E)² + 4h²).
# With w_i = exp(μ_i/T) the coefficients above have C0 = w₁ + w₂ + w₃,
# A₊ = (w₁w₂ + w₁w₃ + w₂w₃)/C0² and A₋ = w₁w₂w₃/C0³, as in Eq. (8) for a field along z.
# Eq. (12) has cosh(h'/T) where this gives cosh(h'/2T), and exp(D/T) in C0 in place of exp(E/T).
D, E, h = 1, 1/4, 1/2
h1 = np.sqrt((D + E)**2 + 4*h**2)
for T in temperatures:
    w1, w2, w3 = np.exp(np.array([(D - E + h1)/2, E, (D - E - h1)/2])/T)
    C0 = w1 + w2 + w3
    A = (w1*w2 + w1*w3 + w2*w3)/C0**2  # A₊
    B = w1*w2*w3/C0**3                 # A₋
    expected = [np.log(C0), 2*A, 3*A*(1 - 2*A) + 3*B,
                10/3*A*(1 - 27/5*A + 8*A**2) + 8*B*(1 - 3*A)]
    print(f"Field along x, T = {T}: largest difference from Eq. (11) is",
          abs(series[f"transverse,{T}"] - expected).max())
