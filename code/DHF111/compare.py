"""Compare with Arlego and Brenig, Phys. Rev. B 84, 134426 (2011).

  tube    ground-state energy per spin, Eq. (7), and energy of one triplet at momentum π
          for j2 = 0 ("pi_gap"), Eq. (10), without its last term in j1⁷
  cos n   terms with cos(nq) in Eq. (A7), the matrix element ⟨q,1|H1 + H2|q,1⟩ between states of
          two triplets on neighbouring rings, with total spin 0 and momentum q. Its terms of
          order 4 depend on the choice of effective Hamiltonian and are not compared.

H1 moves one triplet. Either triplet can stay or jump over the other one, by two rings, so H1
gives 2 t0 + 2 t2 cos(q) with the hopping t_x. H2 is the interaction. GLC gives H2 for pairs with
Sᶻ = m1 and m2. Two spins 1 have total spin 0, 1 and 2 once each, so the sum of the diagonal
elements with m1 + m2 = 0 minus the sum with m1 + m2 = 1 is the element for total spin 0.

Eq. (A7) disagrees beyond the constant. To first order two spins 1 with exchange (j1 + j2)/4 have
the energy -(j1 + j2)/2 in the singlet, and the paper prints +(j1 + j2)/6. That is the energy of
(|+-⟩ + |00⟩ + |-+⟩)/√3, while the singlet is (|+-⟩ - |00⟩ + |-+⟩)/√3. The state with the other sign
has total spin 0 with probability 1/9 and total spin 2 with probability 8/9.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(ratios, values):
    """Coefficients c_m of Σ_m c_m j1ⁿ⁻ᵐ j2ᵐ from its values at j1 = 1 and n+1 or more ratios j2."""
    n = values.shape[1] - 1
    return [np.linalg.lstsq(np.vander(ratios, k + 1, increasing=True), values[:, k])[0]
            for k in range(n + 1)]

ratios, energy = zip(*result["energy"])
energy = polynomial(ratios, np.array(energy))

def pair(n, spin0, spin2):
    """Terms with cos(nq) for a mixture of total spin 0 and 2."""
    values = []
    for _, hopping, interaction in result["pairs"]:
        # Both signs of the displacement together make the cosine.
        H1 = 2*sum(np.array(t) for x, t in hopping if x == 2*n)
        trace = [sum(np.array(v) for m, x, v in interaction if m == M and abs(x) == n)
                 for M in range(3)]
        values.append(H1 + spin0*(trace[0] - trace[1]) + spin2*trace[2])
    return polynomial([ratio for ratio, _, _ in result["pairs"]], np.array(values))

singlet = {f"cos {n}": pair(n, 1, 0) for n in (0, 1)}
mixture = {f"cos {n}": pair(n, 1/9, 8/9) for n in (0, 1)}

explained = 0
for row in reference:
    n = int(row["power"])
    m = int(row["observable"][-1]) if row["observable"] != "pi_gap" else 0  # the power of j2
    source, tolerance = float(Fraction(row["source"])), float(row["tolerance"])
    if row["observable"] == "pi_gap":
        calculated = result["gap"][n]
    elif row["model"] == "tube":
        calculated = energy[n][m]
    else:
        calculated = singlet[row["model"]][n][m]
        explained += abs(mixture[row["model"]][n][m] - source) <= tolerance
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
pairs = sum(row["model"].startswith("cos") for row in reference)
print("The mixture of total spin 0 and 2 gives", explained, "of the", pairs, "terms of Eq. (A7)")
