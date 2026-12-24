import json, glc
outputs = {}
"""Brandt and Stolze, Tables 1 and 2. Longitudinal moments of the spin-half XYZ chain."""
from itertools import product
from math import gcd

# Integer exchange directions separate the homogeneous polynomials through degree 18.
data = {}
for x, y, z in product(range(6), repeat=3):
    if gcd(x, y, z) != 1:  # Homogeneity makes an overall rescaling redundant.
        continue
    exchange = [[-2*x,0,0], [0,-2*y,0], [0,0,-2*z]]  # −Jₐ σᵃ σᵃ / 2
    m = glc.model()
    a = m.add_spin(0.5)
    m.add_exchange(a, a, [1], exchange)
    bulk = glc.frequency_moments(m, order=14)
    bulk.add_observable("z", glc.spin([0,0,2]))  # Pauli σᶻ = 2Sᶻ.
    r = bulk.run(threads=1)
    # The moments through order 14 extend to separation seven in the infinite chain.
    rows = [r.frequency_correlation("z", delta=[j]).real for j in range(8)]

    # Nine commutators on the first spin reach site ten at most.
    m = glc.model()
    sites = [m.add_spin(0.5) for _ in range(11)]
    bonds = [m.cell.bond(a, b, [0]) for a, b in zip(sites, sites[1:])]
    m.add_exchange(bonds, exchange)
    edge = glc.frequency_moments(m, order=18)
    edge.add_observable("z", glc.spin([0,0,2], site=sites[0]))
    r = edge.run(threads=1)
    data[f"{x},{y},{z}"] = rows + [r.frequency_correlation("z").real]

outputs["xyz"] = data

"""Brandt and Stolze, Tables 3 and 4. Spin and bond moments at infinite temperature."""

m = glc.model()
a = m.add_spin(.5)
bond = m.cell.bond(a, a, [1])
m.add_exchange(bond, -2)  # H = −Σ σᵢ·σᵢ₊₁ / 2
bulk = glc.frequency_moments(m, order=12)
bulk.add_observable("e", glc.bond_operator(bond, 4))  # Eq. (I.5) uses σᵢ·σᵢ₊₁.
r = bulk.run(threads=1)
data = {"bulk": [r.frequency_correlation("e", delta=[j]).real for j in range(7)]}

# Eight commutators on the second spin or seven on the third reach site ten.
chain = glc.model()
sites = [chain.add_spin(.5) for _ in range(11)]
bonds = [chain.cell.bond(a, b, [0]) for a, b in zip(sites, sites[1:])]
chain.add_exchange(bonds, -2)
end = glc.frequency_moments(chain, order=16)
for i in (1, 2):
    end.add_observable(f"z{i+1}", glc.spin([0,0,2], site=sites[i]))
for i in range(3):
    end.add_observable(f"e{i+1}", glc.bond_operator(bonds[i], 4))
r = end.run(threads=1)
for label in ("z2", "z3", "e1", "e2", "e3"):
    data[label] = r.frequency_correlation(label).real

outputs["moments"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, default=str, allow_nan=False)
