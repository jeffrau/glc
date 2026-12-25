"""Dalton and Wood, Phys. Rev. 138, A779 (1965). Spin-1/2 Heisenberg ferromagnet with
second- and third-neighbour exchange.

    H = -(J1/2) [Σ_nn σ_i·σ_j + α Σ_nnn σ_k·σ_m] - mH Σ_i σ_zi,  α = J2/J1,
with σ the Pauli matrices and each pair counted once, on the simple cubic, bcc and fcc lattices.
In the equivalent-neighbor model the first two or three shells have the same exchange.
High-temperature series in K = J1/kT for log Z per spin at zero field and for the zero-field
susceptibility, through order five for any α and order six for equal exchange.
"""
import json
import glc

lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "bcc": [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
    "fcc": [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
}

def series(lattice, exchange, order):
    """log Z and χ through K^order, for the given exchange in shells 1, 2, ..."""
    cell = glc.unit_cell(*lattices[lattice])
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=0.5)
    for shell, J in enumerate(exchange, 1):
        if J:
            model.add_exchange(glc.neighbours(cell, shell=shell), -2*J)  # σ_i·σ_j = 4 S_i·S_j
    # GLC's order counts two more powers of β, which belong to the field.
    calc = glc.high_temperature(model, order=order+2, algorithm="abstract_graphs",
                                arithmetic="rational")
    calc.add_observable("sigma_z", glc.spin([0, 0, 2]))
    result = calc.run(threads=8)
    return {"log Z": result.log_partition().coefficients_text,
            "chi": result.susceptibility("sigma_z").coefficients_text}

data = {}
for lattice in lattices:
    # The coefficients through K⁵ are polynomials in α of degree five at most. Six values fix
    # them. α = 1 is the equivalent-neighbor model with two shells.
    data[lattice] = {alpha: series(lattice, [1, alpha], order=6 if alpha == 1 else 5)
                     for alpha in range(-2, 4)}
for lattice in ["sc", "bcc"]:
    data[lattice + "123"] = series(lattice, [1, 1, 1], order=6)

with open("result.json", "w") as f:
    json.dump(data, f)
