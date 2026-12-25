"""Brandt and Stolze, Z. Phys. B 64, 327 (1986), Tables 1-4. Spin-1/2 XYZ chain.

    H = -1/2 Σ_i (Jx σˣ_i σˣ_{i+1} + Jy σʸ_i σʸ_{i+1} + Jz σᶻ_i σᶻ_{i+1})
At infinite temperature the correlations have the short-time expansion, Eq. (I.3),
    <σᶻ_0(t) σᶻ_n(0)> = Σ_l (-1)ˡ M_2l(n) t²ˡ / (2l)!
GLC returns the moments M. They are calculated for a spin in the infinite chain and for the
spins at the end of an open chain. The same is done for the energy density of a bond,
    e_i = Jx σˣ_i σˣ_{i+1} + Jy σʸ_i σʸ_{i+1} + Jz σᶻ_i σᶻ_{i+1}.
"""
import json
from itertools import product
from math import gcd
import glc

sigma_z = [0, 0, 2]  # σᶻ = 2 Sᶻ

def infinite_chain(exchange):
    model = glc.model()
    spin = model.add_spin(0.5)
    bond = model.cell.bond(spin, spin, [1])
    model.add_exchange(bond, exchange)
    return model, bond

def open_chain(exchange):
    # The moment of order 2l involves spins up to l sites away. Eleven sites are enough
    # for every entry in the tables.
    model = glc.model()
    spins = [model.add_spin(0.5) for _ in range(11)]
    bonds = [model.cell.bond(a, b, [0]) for a, b in zip(spins, spins[1:])]
    model.add_exchange(bonds, exchange)
    return model, spins, bonds

# Tables 1 and 2. The moments are homogeneous polynomials in Jx, Jy and Jz with up to 55
# terms. These 175 choices of the couplings determine them. A common factor adds nothing.
xyz = []
for Jx, Jy, Jz in product(range(6), repeat=3):
    if gcd(Jx, Jy, Jz) != 1:
        continue
    exchange = [[-2*Jx, 0, 0], [0, -2*Jy, 0], [0, 0, -2*Jz]]  # σσ/2 = 2 S S

    model, _ = infinite_chain(exchange)
    calc = glc.frequency_moments(model, order=14)
    calc.add_observable("z", glc.spin(sigma_z))
    bulk = calc.run()

    model, spins, _ = open_chain(exchange)
    calc = glc.frequency_moments(model, order=18)
    calc.add_observable("z", glc.spin(sigma_z, site=spins[0]))
    end = calc.run()

    xyz.append({"J": [Jx, Jy, Jz],
                "bulk": [bulk.frequency_correlation("z", delta=[n]).real for n in range(8)],
                "end": end.frequency_correlation("z").real})

# Tables 3 and 4 are for Jx = Jy = Jz = 1, where e = σ·σ = 4 S·S.
model, bond = infinite_chain(-2)
calc = glc.frequency_moments(model, order=12)
calc.add_observable("e", glc.bond_operator(bond, 4))
bulk = calc.run()

model, spins, bonds = open_chain(-2)
calc = glc.frequency_moments(model, order=16)
calc.add_observable("z2", glc.spin(sigma_z, site=spins[1]))
calc.add_observable("z3", glc.spin(sigma_z, site=spins[2]))
for i in range(3):
    calc.add_observable(f"e{i+1}", glc.bond_operator(bonds[i], 4))
end = calc.run()

with open("result.json", "w") as f:
    json.dump({
        "xyz": xyz,
        "bulk energy": [bulk.frequency_correlation("e", delta=[n]).real for n in range(7)],
        "open chain": {name: end.frequency_correlation(name).real
                       for name in ("z2", "z3", "e1", "e2", "e3")},
    }, f)
