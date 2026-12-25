"""Zheng, Oitmaa and Hamer, J. Phys. A 27, 5425 (1994), Tables 2 and 3.

Ising model in a transverse field on the simple, body-centred and face-centred cubic
lattices, with Pauli matrices σ. In the disordered phase, Eq. (2.1),
    H = -Σ_i σᶻ_i - x Σ_<ij> σˣ_i σˣ_j - h Σ_i σˣ_i,
expanded in x about the state with every σᶻ = 1 (Table 2). In the ordered phase the same
model is written as H' = λH, with x = 1/(4λ), h' = 2λh and the axes x and z exchanged,
    H' = -¼ Σ_<ij> σᶻ_i σᶻ_j - λ Σ_i σˣ_i - (h'/2) Σ_i σᶻ_i,
expanded in λ about the state with every σᶻ = 1 (Table 3). Both at zero field h. Ground-state
energy, susceptibility to h and gap, and the magnetization in the ordered phase.
"""
import json
import glc

vectors = {"sc": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
           "bcc": ([-1, 1, 1], [1, -1, 1], [1, 1, -1]),
           "fcc": ([0, 1, 1], [1, 0, 1], [1, 1, 0])}

def ising_model(lattice, field, exchange):
    """One spin per cell in terms of S = σ/2."""
    cell = glc.unit_cell(*vectors[lattice])
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5, field=field)
    model.add_exchange(glc.neighbours(cell), exchange)
    return model

data = {}
# The longest series need several million clusters. The default limit is 100,000.
limits = {"max_clusters": 6_000_000}

# Table 2. GLC expands in the exchange, so x is set to one. Highest powers of x for the
# energy and gap, and for the susceptibility. The paper goes to 14, 14 and 12 for the energy
# and susceptibility and one order less for the gap.
for lattice, order, order_chi in [("sc", 10, 9), ("bcc", 9, 8), ("fcc", 8, 7)]:
    model = ising_model(lattice, [0, 0, 2], [[-4, 0, 0], [0, 0, 0], [0, 0, 0]])
    options = dict(axes=[[0, 0, 1]], algorithm="sites", symmetry=True, limits=limits)

    if lattice == "sc":
        # The same expansion in floating point, which is enough for the printed digits.
        calc = glc.high_field(model, order=order, symmetry=True, limits=limits)
    else:
        calc = glc.ising(model, order=order, arithmetic="rational", **options)
    calc.add_excitations()
    result = calc.run(threads=8)
    energy = [str(c) for c in result.energy.coefficients]
    gap = [str(c) for c in result.band_series([0, 0, 0]).coefficients]  # at zero momentum

    # The response to h is available in floating point only.
    calc = glc.ising(model, order=order_chi, **options)
    calc.add_static_response(glc.spin([2, 0, 0]))  # σˣ
    chi = calc.run(threads=8).static_response().susceptibility.coefficients
    data[lattice] = {"energy": energy, "gap": gap, "chi": chi}

# Table 3. GLC expands in the transverse field, so λ is set to one. Only even powers of λ
# appear. Highest powers for the energy and magnetization, the susceptibility and the gap.
# The paper goes to 24, 24 and 18 on the three lattices, and to 20, 20 and 12 for the gap.
for lattice, order_EM, order_chi, order_gap in [("sc", 20, 18, 16), ("bcc", 18, 16, 14),
                                                ("fcc", 16, 14, 12)]:
    model = ising_model(lattice, [2, 0, 0], [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
    # Large contributions of single clusters cancel, which costs digits. Quadruple precision
    # keeps the thirteen printed ones.
    options = dict(axes=[[0, 0, 1]], algorithm="sites", symmetry=True, limits=limits,
                   arithmetic="quad")

    calc = glc.ising(model, order=order_EM, **options)
    calc.add_observable("M", glc.spin("z"))
    result = calc.run(threads=8)
    energy, moment = result.energy.coefficients, result.expectation("M").coefficients

    calc = glc.ising(model, order=order_chi, **options)
    calc.add_static_response(glc.spin("z"))
    chi = calc.run(threads=8).static_response().susceptibility.coefficients

    calc = glc.ising(model, order=order_gap, **options)
    calc.add_excitations()
    gap = calc.run(threads=8).band_series([0, 0, 0]).coefficients
    data[f"{lattice}_weak"] = {"energy": energy, "M": moment, "chi": chi, "gap": gap}

with open("result.json", "w") as f:
    json.dump(data, f)
