"""Collins and Hamer, Phys. Rev. B 78, 054419 (2008). Spin-1/2 bilayer on the square lattice.

    H = J1 Σ_l Σ_<ij> S_{l,i}·S_{l,j} + J2 Σ_i S_{1,i}·S_{2,i},  l = 1, 2 for the layers,
expanded in λ = J1/J2 about decoupled interlayer dimers, with J2 = 1. Two calculations:
  1. the structure factor and the part of it due to one triplet, Table I
  2. the bound and antibound states of two triplets at k = (π, π), Table II
"""
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
dimer = [cell.add_site([0, 0]) for layer in (1, 2)]
model = glc.model(cell, spin=0.5)
model.add_exchange(*dimer, [0, 0], 1)
for spin in dimer:
    for shift in ([1, 0], [0, 1]):
        model.add_exchange(spin, spin, shift, 1)

# Exchange inside a dimer is the unperturbed part. The rest is multiplied by λ.
def expansion(order):
    return glc.local_product(model, blocks=[dimer], order=order, symmetry=True)

# 1. The paper takes kz = π, so the two layers enter with opposite signs. It goes to order 9.
momenta = {"pi": [1/2, 1/2], "zero": [0, 0]}  # (π, π) and (0, 0) in units of 2π
probe = {"Sz": glc.spin("z", weights=[1, -1])}
calc = expansion(8)
calc.add_excitations(momenta=list(momenta.values()))
calc.add_dynamical_structure_factor(probe)
calc.add_static_structure_factor(probe)
result = calc.run(threads=8)
data = {}
for name, k in momenta.items():
    data[f"one_{name}"] = result.one_particle_weight("Sz", momentum=k).coefficients
    data[f"total_{name}"] = result.variance("Sz", momentum=k).coefficients

# 2. The paper goes to order 8.
calc = expansion(6)
calc.add_two_particle()
result = calc.run(threads=8)
# Pairs of total spin 0 and 2 are symmetric in the two triplets, and pairs of spin 1 are
# antisymmetric. Order 4 already needs about 2000 pair states, close to GLC's usual limit of
# 2048, so the limit is raised. The mesh only estimates the edges of the continuum.
data["pairs"] = []
for exchange in ["symmetric", "antisymmetric"]:
    pairs = result.pair_bound_series([[1/2, 1/2]], flavor_exchange=exchange, mesh=16,
                                     max_dimension=3500)[0]
    data["pairs"] += [[state.multiplicity, state.energy.coefficients] for state in pairs.poles]
data["triplet"] = [[k, result.branches(k)[0].energy.coefficients]
                   for k in ([0, 0], [1/2, 1/2], [1/4, 1/4])]

with open("result.json", "w") as f:
    json.dump(data, f)
