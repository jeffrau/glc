"""Tucker, J. Phys. C 12, 1533 (1979). Diluted spin-1/2 paramagnet on the simple cubic lattice.

    H = -(1/2) Σ_mn [c⁰_mn J₀ Sᶻ_m Sᶻ_n + c⁺_mn J₊ S⁺_m S⁻_n],  Eq. (1), nearest neighbours.
Every pair is counted twice, so with J₀ = 2 and G = J₊/J₀ each bond has
    -2 c⁰ Sᶻ_m Sᶻ_n - 2G c⁺ (Sˣ_m Sˣ_n + Sʸ_m Sʸ_n).
The occupations c⁰ and c⁺ are 0 or 1. This script calculates the sixth frequency moment of
<S_0(t) S_R(0)> at infinite temperature on small clusters, for every choice of the c⁰ and c⁺.
compare.py adds them up for the three kinds of dilution.
"""
import json
from itertools import combinations, product
import glc

steps = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
origin = (0, 0, 0)

def shifted(r, d):
    return tuple(a + b for a, b in zip(r, d))

# The sixth moment has three commutators with H on each spin operator. Each commutator adds at
# most one site, and the two operators must end on the same sites. This allows four sites.
# Clusters with the same bonds have the same moments and differ only in the sites R.
shapes = {}
clusters = {(origin,)}
for n in (2, 3, 4):
    clusters = {(origin, *sorted({*cluster[1:], shifted(r, d)}))
                for cluster in clusters for r in cluster for d in steps
                if shifted(r, d) not in cluster}
    for cluster in sorted(clusters):
        bonds = tuple((i, j) for i, j in combinations(range(n), 2)
                      if any(shifted(cluster[i], d) == cluster[j] for d in steps))
        shapes.setdefault(bonds, []).append(cluster)

data = []
for bonds, positions in shapes.items():
    n = len(positions[0])
    moments = []
    # Two switches (c⁺, c⁰) for each bond. With all of them off the moment is zero.
    for switches in list(product((0, 1), repeat=2*len(bonds)))[1:]:
        moments.append([])
        for G in range(4):  # The moment is a polynomial in G². Four values fix it.
            model = glc.model()
            spins = [model.add_spin(0.5) for _ in range(n)]
            for (i, j), c_plus, c_zero in zip(bonds, switches[::2], switches[1::2]):
                if c_plus or c_zero:
                    model.add_exchange(spins[i], spins[j], [0], [
                        [-2*G*c_plus, 0, 0], [0, -2*G*c_plus, 0], [0, 0, -2*c_zero]])
            calc = glc.frequency_moments(model, order=6)
            calc.add_observable({"x": glc.spin("x"), "z": glc.spin("z")})
            result = calc.run()
            moments[-1].append([
                [result.frequency_correlation((axis, spins[0]), (axis, s))[6].real for axis in "xz"]
                for s in spins])
    data.append({"bonds": bonds, "positions": positions, "moments": moments})

with open("result.json", "w") as f:
    json.dump(data, f)
