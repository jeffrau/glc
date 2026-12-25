"""Gelfand, Phys. Rev. B 42, 8206 (1990). Spin-1/2 J1-J2 model on the square lattice, J1 = 1.

Eq. (2.1). A dimer covering D of the nearest-neighbour bonds is the unperturbed part and all
other bonds carry λ,
    H = Σ_{ij in D} S_i·S_j + λ [ Σ_{ij not in D} S_i·S_j + J2 Σ_<<ij>> S_i·S_j ],
with nearest neighbours in the second sum and second neighbours in the third.
  columnar      spin correlations at (π,π) and (π,0), Table I, and energy, Fig. 5
  striped       energy, Fig. 5
  checkerboard  energy, Fig. 5, and response to a field that favours horizontal over vertical
                dimers, Table II
"""
import json
import glc

# Each covering of Fig. 1 as a cell and its dimers. The spacing between spins is one.
coverings = {
    "columnar": ([[2, 0], [0, 1]], [[(0, 0), (1, 0)]]),
    "striped": ([[4, 0], [0, 2]], [[(0, 0), (1, 0)], [(0, 1), (1, 1)],
                                   [(2, 0), (2, 1)], [(3, 0), (3, 1)]]),
    "checkerboard": ([[2, 2], [2, -2]], [[(0, 0), (1, 0)], [(0, 1), (1, 1)],
                                         [(2, 0), (2, 1)], [(3, 0), (3, 1)]]),
}

def dimerized(covering, J2):
    vectors, dimers = coverings[covering]
    cell = glc.unit_cell(*vectors)
    blocks = [[cell.add_site(r) for r in dimer] for dimer in dimers]
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    if J2:
        model.add_exchange(glc.neighbours(cell, shell=2), J2)
    return cell, model, blocks

data = {"correlations": {}, "energy": {}, "response": {}}

# Table I, at (π, ky) with ky = π or 0. In units of the reciprocal vectors of the columnar cell,
# which is two spins long, this is (1, ky/2π).
for J2 in [0.5, 0.6]:
    cell, model, blocks = dimerized("columnar", J2)
    calc = glc.local_product(model, blocks=blocks, order=5, symmetry=True)
    calc.add_static_structure_factor({"Sz": glc.spin("z")})
    result = calc.run(threads=8)
    for ky in [0.5, 0]:
        data["correlations"][f"{J2},{ky}"] = {
            "S": result.variance("Sz", momentum=[1, ky]).coefficients,
            "xi^2": result.correlation_length_squared("Sz", momentum=[1, ky]).coefficients}

# Fig. 5, to the order needed for the [2/3] and [2/2] approximants.
for covering, order, values in [("columnar", 5, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
                                ("striped", 4, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
                                ("checkerboard", 4, [0.5, 0.6, 0.7, 0.8])]:
    for J2 in values:
        cell, model, blocks = dimerized(covering, J2)
        result = glc.local_product(model, blocks=blocks, order=order, symmetry=True).run(threads=8)
        data["energy"][f"{covering} {J2}"] = result.energy.coefficients

# Table II. The field multiplies S_i·S_j on horizontal dimers and -S_i·S_j on vertical ones.
for J2 in [0, 0.4, 0.5, 0.6, 0.7, 1]:
    cell, model, blocks = dimerized("checkerboard", J2)
    # With second neighbours, order 6 needs more than the default limit of 100,000 clusters.
    calc = glc.local_product(model, blocks=blocks, order=6, symmetry=True,
                             limits={"max_clusters": 3_000_000})
    field = glc.bond_operator([cell.bond(i, j, [0, 0]) for i, j in blocks], tensors=[1, 1, -1, -1])
    calc.add_static_response(field)
    data["response"][J2] = calc.run(threads=8).static_response().susceptibility.coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
