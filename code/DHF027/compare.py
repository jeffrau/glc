"""Compare with Dusuel, Schmidt and Vidal, Phys. Rev. Lett. 100, 177204 (2008), at Jz = 1/2.

  constant, plaquette  E_0 and c in the energy per dimer E_0 + c Σ_p W_p/N, Eq. (9)
  Cxx_Cyy, Czz         correlations on x, y and z links, Eqs. (10) and (11)
  I2z                  probability of two fermions after σᶻ on one site, Eq. (14)
  I2y, I4y             probability of two and four fermions after σʸσˣ, Eqs. (15) and (16)
  P0                   change of the probability of no fermions, per σᶻ in a string and
                       per axis x or y, Eq. (17)
"one" is the term without Jx and Jy, "pure" the coefficient of Jxⁿ + Jyⁿ, and the others are
coefficients of Jx²Jy² and of Jx⁴Jy² + Jx²Jy⁴.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

patch = [(i, j) for i in range(-3, 4) for j in range(-3, 4) if abs(i) + abs(j) <= 3]

def link(P, r):
    """Correlation <σᵅσᵅ> on the link from dimer (0, 0) to dimer r."""
    return -2*np.array(P)[:, 2*patch.index((0, 0)), 2*patch.index(r) + 1]

def energy(P, Jy):
    """Energy per dimer, -Σ_α J_α <σᵅσᵅ>, through order five."""
    e = -link(P, (0, 0))/2
    e[1:] -= (link(P, (1, 0)) + Jy*link(P, (0, 1)))[:-1]
    return e

def fermions(before, after):
    """Probabilities of two and four fermions, through order six.

    The states before and after are related by independent creation of pairs. The pair
    probabilities p are the eigenvalues of D², four times each, where D is the change of the
    projector onto the negative levels.
    """
    def multiply(a, b):
        return [sum(a[j] @ b[k-j] for j in range(k+1)) for k in range(7)]
    D = np.subtract(after, before)
    D = [*D, 0*D[0]]  # D starts at order one, so its sixth order does not enter D².
    D2 = multiply(D, D)
    D4 = multiply(D2, D2)
    D6 = multiply(D4, D2)
    # Sums of p, p² and p³, and from them the sums over sets of one, two and three pairs.
    s1, s2, s3 = [np.array([np.trace(m) for m in power])/4 for power in (D2, D4, D6)]
    s11 = np.convolve(s1, s1)[:7]
    e1 = s1
    e2 = (s11 - s2)/2
    e3 = (np.convolve(s11, s1)[:7] - 3*np.convolve(s1, s2)[:7] + 2*s3)/6
    # Exactly one or two pairs created, by inclusion and exclusion.
    return e1 - 2*e2 + 3*e3, e2 - 3*e3

def separate(name, axis, both):
    """Pure and mixed coefficients from the series at Jy = 0 and at Jy = Jx.

    Exchanging x and y is a symmetry, so Jx⁴Jy² and Jx²Jy⁴ have the same coefficient.
    """
    mixed = both - 2*axis
    return {(name, "one"): axis, (name, "pure"): axis, (name, "Jx2_Jy2"): mixed,
            (name, "Jx4_Jy2_and_Jx2_Jy4"): mixed/2}

quantities = {}
for Jy in [0, 1]:
    P = {name: result[f"{name}, Jy {Jy}"] for name in ["free", "full", "z", "y"]}
    free, full = energy(P["free"], Jy), energy(P["full"], Jy)
    I2z, _ = fermions(P["free"], P["z"])
    I2y, I4y = fermions(P["free"], P["y"])
    # Every W_p is +1 without vortices and -1 with a vortex in each plaquette.
    quantities[Jy] = {"constant": (free + full)/2, "plaquette": (free - full)/2,
                      "Cxx_Cyy": link(P["free"], (1, 0)), "Czz": link(P["free"], (0, 0)),
                      "I2z": I2z, "I2y": I2y, "I4y": I4y}
series = {}
for name in quantities[0]:
    series.update(separate(name, quantities[0][name], quantities[1][name]))

# At second order the lost probability is the trace of D² over 4, as above.
loss = []
for m in [1, 2, 3, 4, 25]:
    for Jy in [1, 0.5]:
        before, after = np.array(result[f"string {m}, Jy {Jy}"])
        loss.append(np.sum((after[1] - before[1])**2)/4 / (m*(1 + Jy**2)))
print(f"Lost probability over m(Jx² + Jy²): {min(loss):.12f} to {max(loss):.12f}")
series["P0", "per_flip_per_axis"] = [0, 0, -np.mean(loss)]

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
