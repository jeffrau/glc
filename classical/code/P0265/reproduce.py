"""Thomaz and Rojas, Condens. Matter Phys. 15, 13706 (2012), Eq. (13).

Ising chain of spin S with single-ion anisotropy in a longitudinal field, Eq. (1),
    H' = Σ_i [J' Sᶻ_i Sᶻ_i+1 - h' Sᶻ_i + D' (Sᶻ_i)²].
The paper expands the free energy per site to order β² for any S.

Only Sᶻ appears in H', so it can be built from signs. With b signs σ_a = ±1,
    Sᶻ = Σ_a 2ᵃ σ_a / 2,  a = 0 to b - 1,
takes each value from -S to S once, for S = (2ᵇ - 1)/2. So b = 1 to 4 gives S = 1/2, 3/2, 7/2 and 15/2.
"""
import json
from fractions import Fraction
import glc

z = glc.spin_components()[2]
unit = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]

# Each term of the free energy to order β² contains one or two of the three couplings.
couplings = {"J": (1, 0, 0), "h": (0, 1, 0), "D": (0, 0, 1),
             "JD": (1, 0, 1), "hD": (0, 1, 1), "Jh": (1, 1, 0)}
data = {}
for b in (1, 2, 3, 4, "infinity"):
    if b == "infinity":
        # For S → ∞ the scaled projection Sᶻ/√(S(S+1)) is uniform between -1 and 1, like one
        # component of a unit vector.
        spin, weights = glc.classical_heisenberg(), [1]
    else:
        spin, weights = glc.classical_ising(), [Fraction(2**a, 2) for a in range(b)]
    data[b] = {}
    for name, (J, h, D) in couplings.items():
        chain = glc.model()  # one cell per site of the paper's chain
        parts = [chain.add_spin(spin, onsite=D*(w*z)**2 - h*w*z) for w in weights]
        for i, w in enumerate(weights):
            for j, v in enumerate(weights):
                if D and i < j:  # the cross terms of D (Sᶻ)²
                    chain.add_exchange(parts[i], parts[j], [0], [[2*D*w*v*x for x in row] for row in unit])
                if J:
                    chain.add_exchange(parts[i], parts[j], [1], [[J*w*v*x for x in row] for row in unit])
        calc = glc.high_temperature(chain, order=3, arithmetic="rational")
        log_Z = calc.run().log_partition(per="cell")
        data[b][name] = [str(c) for c in log_Z.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f)
