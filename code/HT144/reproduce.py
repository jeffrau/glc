"""Mason and Tucker, Solid State Commun. 33, 329 (1980). Anisotropic paramagnet with diluted bonds.

    H = -½ Σ_mn [c⁰_mn J₀ Sᶻ_m Sᶻ_n + c⁺_mn J₊ S⁺_m S⁻_n]
      = -Σ_<mn> [c⁰_mn J₀ Sᶻ_m Sᶻ_n + c⁺_mn J₊ (Sˣ_m Sˣ_n + Sʸ_m Sʸ_n)].
c⁰ and c⁺ are 1 or 0 at random, so a bond can lose its longitudinal or transverse part.

The paper writes the sixth frequency moment at infinite temperature as a sum over small
diagrams. This script calculates two of them, the correlations <Sˣ Sˣ> and <Sᶻ Sᶻ> between
the ends of an open chain of two bonds (diagram 2) or three bonds (diagram 4). All bonds are
needed to join the ends, so no smaller diagram contributes.
"""
import json
from itertools import product
import glc

data = {}
for S in [0.5, 1, 1.5]:
    for Jp, J0 in [(1, 0), (1, 1), (2, 1), (-1, 1)]:
        # (c⁺, c⁰) for one bond. If both are 0 the ends are not joined and the moment is 0.
        # Dilution is calculated for J₊ = 2, J₀ = 1 only.
        choices = [(1, 1), (1, 0), (0, 1)] if Jp == 2 else [(1, 1)]
        for n in [2, 3]:
            for bonds in product(choices, repeat=n):
                model = glc.model()
                spins = [model.add_spin(S) for _ in range(n+1)]
                for i, (cp, c0) in enumerate(bonds):
                    model.add_exchange(spins[i], spins[i+1], [0],
                                       [[-cp*Jp, 0, 0], [0, -cp*Jp, 0], [0, 0, -c0*J0]])
                calc = glc.frequency_moments(model, order=6)
                for axis in "xz":
                    calc.add_observable(axis, glc.spin(axis))
                result = calc.run()
                for axis in "xz":
                    M = result.frequency_correlation((axis, spins[0]), (axis, spins[n]))
                    data.setdefault(f"{S},{Jp},{J0},{axis},{n}", []).append([bonds, M[6].real])

with open("result.json", "w") as f:
    json.dump(data, f)
