"""Oitmaa, Hamer and Zheng, Series Expansion Methods (Cambridge, 2006), Chapter 4.

Transverse-field Ising model with exchange J and field Γ, in Pauli matrices σ = 2S:
    disordered phase, Eqs. (4.12) and (4.46):  H/Γ = Σ_i (1 - σᶻ_i) - μ Σ_<ij> σˣ_i σˣ_j,  μ = J/Γ
    ordered phase, Eqs. (4.16) and (4.49):     H/J = Σ_<ij> (1 - σᶻ_i σᶻ_j) - λ Σ_i σˣ_i,  λ = Γ/J.
In both phases the unperturbed ground state has all spins up. Energies, magnetization,
susceptibility and one-particle hopping in powers of μ or λ, for the chain, open
chains, and the square and simple cubic lattices. The constants are added in compare.py.
"""
import json
import glc

# The exchange tensors are for S = σ/2. The field term is -h·S.
exchange = {"disordered": [[-4, 0, 0], [0, 0, 0], [0, 0, 0]],
            "ordered": [[0, 0, 0], [0, 0, 0], [0, 0, -4]]}
field = {"disordered": [0, 0, 2], "ordered": [2, 0, 0]}
up = [0, 0, 1]
magnetization = glc.spin([0, 0, 2])  # Σ_i σᶻ_i

def lattice(phase, dimension):
    """Chain, square or simple cubic lattice."""
    cell = glc.unit_cell(*[[int(i == j) for j in range(dimension)] for i in range(dimension)])
    cell.add_site([0]*dimension)
    model = glc.model(cell, spin=0.5, field=field[phase])
    model.add_exchange(glc.neighbours(cell), exchange[phase])
    return model

def open_chain(phase, n):
    """n sites in a row. In the ordered phase the spins beyond both ends are fixed up."""
    cell = glc.unit_cell([n])
    spins = [cell.add_site([i]) for i in range(n)]
    model = glc.model(cell, spin=0.5, field=field[phase])
    for a, b in zip(spins, spins[1:]):
        model.add_exchange(a, b, [0], exchange[phase])
    if phase == "ordered":
        # A fixed neighbour acts as a field 2 along z on S.
        model.set_field(spins[0], [2, 0, 2])
        model.set_field(spins[-1], [2, 0, 4 if n == 1 else 2])
    return model

data = {"E": {}, "M": {}, "chi": {}}

# Energy in the disordered phase, for open chains (Table 4.2) and the infinite chain, Eq. (4.15).
chains = {n: open_chain("disordered", n) for n in range(1, 8)}
for n, model in [*chains.items(), ("infinite", lattice("disordered", 1))]:
    calc = glc.ising(model, axes=[up]*len(model.cell.sites), order=12, arithmetic="rational")
    data["E"][n] = calc.run().energy_per_cell.coefficients

# Magnetization and susceptibility in the ordered phase, for open chains (Tables 4.4 and 4.5)
# and the infinite chain, Eq. (4.21) and Table 4.6. The book's susceptibility goes to λ⁴².
chains = {n: open_chain("ordered", n) for n in range(1, 6)}
for n, model in [*chains.items(), ("infinite", lattice("ordered", 1))]:
    calc = glc.ising(model, axes=[up]*len(model.cell.sites), order=22 if n == "infinite" else 10,
                     algorithm="sites")
    calc.add_observable("M", magnetization)
    calc.add_static_response(magnetization)
    result = calc.run(threads=8)
    data["M"][n] = result.expectation("M", per="cell").coefficients
    data["chi"][n] = result.static_response(per="cell").susceptibility.coefficients
data["E ordered"] = result.energy.coefficients  # infinite chain

# Table 4.6, susceptibility in the disordered phase to a uniform field on σˣ. The book goes to μ²².
model = lattice("disordered", 1)
calc = glc.local_product(model, blocks=[[model.cell.sites[0]]], order=20, algorithm="inverse_response")
calc.add_static_response(glc.spin([2, 0, 0]), wavevector=[0])
data["chi disordered"] = calc.run(threads=8).static_response().susceptibility.coefficients

# One-particle hopping amplitudes. Exact numbers for Tables 4.8 and 4.11 in the disordered phase.
# The other series are also summed in Figs. 4.6 and 4.7 and go to the book's order.
hopping = [("chain", "disordered", 1, 8, "rational"),
           ("sq", "disordered", 2, 4, "rational"),
           ("sc", "disordered", 3, 3, "rational"),
           ("sc_long", "disordered", 3, 9, None),
           ("sq_ordered", "ordered", 2, 18, None),
           ("sc_ordered", "ordered", 3, 16, None)]
data["hopping"] = {}
for name, phase, dimension, order, arithmetic in hopping:
    # sc_long has more than 200,000 clusters, above the default limit of 100,000.
    calc = glc.ising(lattice(phase, dimension), axes=[up], order=order, algorithm="sites",
                     symmetry=True, arithmetic=arithmetic, limits={"max_clusters": 500_000})
    calc.add_excitations()
    amplitudes = calc.run(threads=8).hopping
    data["hopping"][name] = [[r[:dimension], [c.real for c in series]]
                             for (_, _, r), series in amplitudes.items()]

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # exact fractions become strings
