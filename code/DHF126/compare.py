"""Compare with Tennant et al., Phys. Rev. B 67, 054414 (2003).

Eq. (4), intensity of one magnon (quoted from Barnes, Riera and Tennant),
    S⁺⁻(Q) = (1 - cos Q·ρ) [1 - 5α²/16 - 3α³/32 + (α/2 - α²/8 - 5α³/192) cos kd
                            + (3α²/16 + 7α³/48) cos 2kd + (5α³/64) cos 3kd]
Eqs. (A16) and (A17), energy and intensity of the S = 1 bound state,
    ω = 2 - (α/4)[1 + 4 cos²(kd/2)],
    S⁺⁻(Q) = (α/4)² [1 - 4 cos²(kd/2)] [sin(Q·(ρ+d)/2) + 3 sin(Q·(ρ-d)/2)]²
Sec. V B, binding energy at kd = 3π, also quoted,  α/4 - 13α²/32

The reference file has the bound state evaluated at Q·ρ = kd/3 for each kd/2π.

GLC finds another term in the intensity of one magnon,
    sin(Q·ρ) [(α²/4 + 7α³/96) sin kd + (α³/48) sin 2kd].
Eq. (4) has none, so its reference values are zero and these three disagree. The α² term
also follows from the amplitude in Collins, Hamer and Zheng, Phys. Rev. B 74, 144414, Eq. (75).
"""
import csv
import json
import numpy as np
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# S⁺⁻ is the sum of the xx and yy intensities, and Eq. (4) counts it per dimer, as the
# amplitude A_Q in Eq. (A5) shows. GLC gives zz per spin.
to_paper = 4

kd = 2*np.pi*np.array(result["momenta"])[:, 0]
Q_rho = kd/3
waves = {f"cos{m}": (1 - np.cos(Q_rho))*np.cos(m*kd) for m in range(4)}
waves |= {f"sine{m}": np.sin(Q_rho)*np.sin(m*kd) for m in range(1, 4)}
basis = np.array(list(waves.values())).T
intensity = to_paper*np.array(result["one magnon"])
fit, *_ = np.linalg.lstsq(basis, intensity, rcond=None)
print("largest deviation of the intensity from this form:", abs(basis @ fit - intensity).max())

series = {("Eq4", name): values for name, values in zip(waves, fit)}
for k, state in result["bound"].items():
    series["bound", f"energy {k}"] = state["energy"]
    series["bound", f"intensity {k}"] = to_paper*np.array(state["intensity"])

# Two free magnons with total kd = 3π, one of them at p. The terms in cos p and cos 3p
# cancel in the sum, so the lower edge of the continuum is the minimum of the α² term.
p = 2*np.pi*np.arange(16)/16
hop = np.array(result["hopping"])
hop[1:] *= 2  # hops to the left and right
n = np.arange(4)
pair = (np.cos(np.outer(p, n)) + np.cos(np.outer(3*np.pi - p, n))) @ hop
edge = pair[np.argmin(pair[:, 2])]
series["3pi", "binding"] = edge - np.array(result["bound"]["1.5"]["energy"])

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
