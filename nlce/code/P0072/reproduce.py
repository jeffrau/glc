"""Schäfer, Placke, Benton and Moessner, Phys. Rev. Lett. 131, 096702 (2023).

Heisenberg antiferromagnets tiled by hard hexagons or squares, Eq. (1),
    H = J Σ_strong S_i·S_j + J Σ_weak S_i·S_j,  J = 1.
Strong bonds are the edges of the plaquettes. Four weak bonds join an edge of one plaquette to
an edge of the next (Fig. 1). Numerical linked cluster expansion in plaquettes, through two:
the ground state for S = 1/2 and 1 (Tables I and S4) and the energy at T > 0 (Fig. 2a).
"""
import csv
import json
import glc

def lattice(q, S):
    """Plaquettes of q spins, one per unit cell. Returns the model and its weak bonds.

    q = 4 is the checkerboard lattice and q = 6 the ruby lattice. In the pyrochlore lattice a
    hexagon also meets six others through four bonds each, so that the clusters of one and two
    hexagons, and their number per spin, are those of the ruby lattice.
    """
    if q == 4:
        cell = glc.unit_cell([1, 0], [0, 1], coordinates="fractional")
        neighbour = [[1, 0], [0, 1]]
    else:
        cell = glc.unit_cell([1, 0], [1/2, 3**0.5/2], coordinates="fractional")
        neighbour = [[1, 0], [0, 1], [-1, 1]]
    spins = [cell.add_site([n/q, 0]) for n in range(q)]  # The positions play no role.
    model = glc.model(cell, spin=S)
    for n in range(q):
        model.add_exchange(spins[n], spins[(n + 1) % q], [0, 0], 1)
    # Edge k, between spins k and k+1, faces the opposite edge of the neighbour in direction k.
    weak = []
    for k, shift in enumerate(neighbour):
        for i in (k, k + 1):
            for j in (k + q//2, (k + q//2 + 1) % q):
                weak.append(model.add_exchange(spins[i], spins[j], shift, 1).bond)
    return model, weak

# Evaluate at the temperatures read from Fig. 2(a).
with open("reference.csv") as f:
    T = sorted({float(row["x"]) for row in csv.DictReader(f) if row["x"]})

data = {"T": T}
for q in (4, 6):
    for S in (0.5, 1):
        model, weak = lattice(q, S)
        calc = glc.nlce(model, expansion=glc.cells(), order=2, ground_state=True)
        if S == 0.5:  # Table S4 has no S = 1.
            identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            calc.add_expectation("weak", glc.bond_operator(weak, identity))
        result = calc.run(threads=8)
        ground = {"energy": [result.energy.at_order(n)[0] for n in (1, 2)]}
        if S == 0.5:  # Σ_weak <S_i·S_j>
            ground["weak"] = [result.expectation("weak").at_order(n)[0] for n in (1, 2)]
        data[f"q={q} S={S}"] = ground  # per spin, through one and two plaquettes

model, _ = lattice(6, 0.5)
result = glc.nlce(model, expansion=glc.cells(), order=2, temperatures=T).run(threads=8)
data["thermal energy"] = [result.energy.at_order(n) for n in (1, 2)]

with open("result.json", "w") as f:
    json.dump(data, f)
