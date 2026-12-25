"""Tucker, J. Phys. C 18, 885 (1985). Sixth moment of an anisotropic paramagnet with dilution.

    H = -½ Σ_mn [J0 c⁰_mn Sᶻ_m Sᶻ_n + J+ c⁺_mn S⁺_m S⁻_n]
on a spin-1/2 chain with nearest-neighbour exchange and J+ = 1. The sum counts each bond
twice, so a bond has -J0 c⁰ SᶻSᶻ - J+ c⁺ (SˣSˣ + SʸSʸ). The numbers c⁰ and c⁺ are 0 or 1:
    site, Eq. (1): c⁰ = c⁺ = c_m c_n, where site n is occupied (c_n = 1) with probability c.
    bond, Eq. (5): c⁰ = c⁺, equal to 1 with probability c.
    split, Eq. (8): c⁰ and c⁺ are independent, equal to 1 with probability c0 and c+.
Longitudinal sixth moment at infinite temperature, averaged over the dilution,
    ω⁶ = Σ_R exp(ikR) <[H,[H,...[H, Sᶻ_R]...]] Sᶻ_0>  (six commutators, ħ = 1).

Each site gets extra states that H does not change. At infinite temperature all states are
equally likely, which gives the average over the dilution.
"""
import json
from fractions import Fraction
import numpy as np
import glc

S = {"x": np.array([[0, 1], [1, 0]])/2,
     "y": np.array([[0, -1j], [1j, 0]])/2,
     "z": np.array([[1, 0], [0, -1]])/2}

def switch(c):
    """Projector on one of 1/c states."""
    return np.diag([1] + [0]*(c.denominator - 1))

half, third = Fraction(1, 2), Fraction(1, 3)
data = {}
# For diluted sites and bonds the first number is c and the second is not used.
for dilution, cplus, c0 in [
    ("site", 1, 1), ("site", 2*third, 1), ("site", half, 1), ("bond", half, 1),
    ("split", half, half), ("split", half, 1), ("split", 1, half),
    ("split", third, half), ("split", half, third),
]:
    if dilution == "site":
        # An empty site is a state without spin. There are 2/c states, two of them magnetic.
        empty = int(2/cplus) - 2
        spin = {k: np.pad(S[k], (0, empty)) for k in S}
        left = spin
    else:
        # The site on the left of a bond carries its switches.
        plus, zero = switch(cplus), switch(c0)
        if dilution == "bond":
            zero = plus
        else:
            plus, zero = np.kron(plus, np.eye(len(zero))), np.kron(np.eye(len(plus)), zero)
        spin = {k: np.kron(np.eye(len(plus)), S[k]) for k in S}
        left = {k: np.kron(zero if k == "z" else plus, S[k]) for k in S}

    for J0 in (half, 1, 2):
        model = glc.model()
        operators = spin | {"left" + k: left[k] for k in S}
        site = model.add_local(np.zeros_like(spin["z"]), operators)
        for k, J in [("x", 1), ("y", 1), ("z", float(J0))]:
            model.add_product(site, "left" + k, site, k, [1], -J)
        calc = glc.frequency_moments(model, order=6)
        calc.add_observable("Sz", glc.operator(site, "z"))
        result = calc.run()
        for q in (6, 4, 2):  # k = 2π/q
            moments = result.frequency_moments("Sz", momentum=[1/q], per="cell")
            data[f"{dilution},{cplus},{c0},{J0},{q}"] = moments[6].real

with open("result.json", "w") as f:
    json.dump(data, f, indent=1)
