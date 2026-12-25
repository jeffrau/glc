"""Butera and Comi, Phys. Rev. B 46, 11141 (1992), Section II, for spin dimensionality n = 2.

RPⁿ⁻¹ model on the square lattice. The spins s are n-component unit vectors with weight, Eq. (1),
    exp{ (β/2) Σ_<xy> [s(x)·s(y)]² },  each bond counted once.
The paper gives series in β for every n. Only n = 2 is calculated here, where the model is
one of planar rotators. If s has angle θ and S is the unit vector with angle 2θ, then
    [s(x)·s(y)]² = cos²(θ_x - θ_y) = [1 + S(x)·S(y)]/2.
Up to a constant the weight is exp{ K Σ_<xy> S(x)·S(y) } with K = β/4, and S covers the
circle uniformly. The series below are in powers of K, for H = -Σ_<xy> S(x)·S(y).
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_spin(2))
model.add_exchange(glc.neighbours(cell), -1)

# Free energy and susceptibility. The order counts two powers of K that belong to the field,
# so 10 gives the susceptibility through K⁸, the paper's last order.
calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
calc.add_observable("Sx", glc.spin("x"))
thermal = calc.run()

# Correlations <Sˣ(0) Sˣ(x)> for every x, through K⁸.
calc = glc.high_temperature(model, order=8, symmetry=True)
calc.add_static_structure_factor({"Sx": glc.spin("x")})
pairs = calc.run(threads=8).connected_correlations("Sx", "Sx")

data = {
    "log Z": [str(c) for c in thermal.log_partition().coefficients],
    "T chi": [str(c) for c in thermal.susceptibility("Sx").coefficients[1:]],
    "correlations": [[r, [c.real for c in series]] for r, series in pairs.items()],
}

with open("result.json", "w") as f:
    json.dump(data, f)
