"""Vidal, Schmidt and Dusuel, arXiv:0809.1553. The Kitaev honeycomb model,
    H = -Σ_α J_α Σ_<ij>_α σᵅ_i σᵅ_j,  α = x, y, z,
with Jz = 1/2, expanded in Jx and Jy about isolated z links (dimers).

For a fixed set of vortices the model reduces to one particle hopping on the honeycomb
lattice, with amplitude ±2J_α on each link (Appendix F). The signs set the vortices, and
the ground state fills every negative level. The particle is represented here by one
flipped spin in an XY magnet. Dimers sit at i n1 + j n2, and the x and y links join
dimers separated by n1 and n2.
"""
import json
import glc

def hopping(t):
    """XY exchange that moves a flipped spin with amplitude t."""
    return [[2*t, 0, 0], [0, 2*t, 0], [0, 0, 0]]

data = {}

# 1. Uniform and striped vortices with Jx = Jy = λ. An isolated dimer has levels ±2Jz = ±1.
# A field raises both by 4, so that no flip is the ground state. The hopping of the lowest
# excitation is then the full Hamiltonian of the negative levels, plus 4 on the diagonal.
patterns = {               # sign of the x links in each row of the cell, and its shift
    "free": ([1], 0),            # no vortices, Eq. (43)
    "full": ([1, -1], 0),        # a vortex in every plaquette, Eq. (48)
    "rows": ([1, 1, -1, -1], 1),   # vortices in every second horizontal row, Eq. (50)
    "bands": ([1, 1, -1, -1], 0),  # vortices in every second diagonal band, Eq. (51)
}
for name, (signs, shift) in patterns.items():
    rows = len(signs)
    cell = glc.unit_cell([1, -shift], [0, rows])
    dimers = [(cell.add_site([0, j]), cell.add_site([0.25, j])) for j in range(rows)]
    model = glc.model(cell, spin=0.5, field=[0, 0, 4])
    strong = []
    for j, (a, b) in enumerate(dimers):
        strong.append(model.add_exchange(a, b, [0, 0], hopping(1)))
        # n1 leads to row j + shift of the next cell, and n2 to row j + 1.
        to, _ = dimers[(j + shift) % rows]
        model.add_exchange(b, to, [1, (j + shift)//rows], hopping(2*signs[j]))
        to, _ = dimers[(j + 1) % rows]
        model.add_exchange(b, to, [0, (j + 1)//rows], hopping(2))
    # Four dimers in the cell need more than the default 100,000 clusters.
    calc = glc.local_product(model, blocks=dimers, strong=strong, order=10,
                             limits={"max_clusters": 1_000_000})
    calc.add_excitations()
    hops = calc.run(threads=8).hopping
    data[name] = [[c.real for c in hops[j, j, (0, 0, 0)]] for j in range(rows)]

# 2. A single chain, Jy = 0 and Jx = λ. On each dimer σᶻσᶻ is an Ising spin that σˣ flips,
# giving a transverse-field Ising chain, H = Σ_i [-½ Z_i - λ X_i X_{i+1}].
cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5, field=[0, 0, 1])
model.add_exchange(glc.neighbours(cell), [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
calc = glc.ising(model, axes=[[0, 0, 1]], order=10, algorithm="sites", arithmetic="rational")
calc.add_excitations()
result = calc.run()
data["chain"] = {"energy": result.energy.coefficients_text,
                 "hopping": {r: [str(c) for c in series]
                             for (_, _, (r, _, _)), series in result.hopping.items() if r >= 0}}

# 3. Strings of m = 0 to 4 operators σᶻ on neighbouring dimers in a horizontal row, Eq. (65).
# Each σᶻ reverses both weak links at one end of its dimer. The ground states before and
# after are compared through their projectors onto the negative levels, on an open patch.
# Through order six a particle goes at most three dimers away from the string and back.
string = [(k, -k) for k in range(4)]
patch = [(i, j) for i in range(-3, 7) for j in range(-6, 4)
         if min(abs(i-k) + abs(j-l) for k, l in string) <= 3]
for Jy in [0, 1]:  # Jx = λ and Jy = 0 or λ
    for m in range(5):
        cell = glc.unit_cell([12, 0], [0, 12])  # The patch does not touch its images.
        dimers = {r: (cell.add_site(r), cell.add_site([r[0] + 0.25, r[1]])) for r in patch}
        model = glc.model(cell, spin=0.5, field=[0, 0, 6])
        strong = []
        for (i, j), (a, b) in dimers.items():
            strong.append(model.add_exchange(a, b, [0, 0], hopping(1)))
            for to, J in [((i+1, j), 1), ((i, j+1), Jy)]:
                if J and to in dimers:
                    sign = -1 if to in string[:m] else 1
                    model.add_exchange(a, dimers[to][1], [0, 0], hopping(2*sign*J))
        # The projectors differ from order one, so order five gives their squared
        # difference through order six.
        calc = glc.local_product(model, blocks=list(dimers.values()), strong=strong, order=5)
        calc.add_excitations(momenta=[[0, 0]], evaluate_at=0)
        calc.add_dynamical_structure_factor(
            {str(i): glc.spin([2, 0, 0], site=site) for i, site in enumerate(cell.sites)})
        # Sum over the lower levels k of <0|2Sˣ_i|k><k|2Sˣ_j|0>, normalized per spin.
        tensor = calc.run(threads=8).spectrum([[0, 0]], at=0)[0]["total_tensor_series"]
        data[f"string {m}, Jy {Jy}"] = [[[len(cell.sites)*re for re, _ in row] for row in order]
                                        for order in tensor]

with open("result.json", "w") as f:
    json.dump(data, f)
