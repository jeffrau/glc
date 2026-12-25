"""Bühler, Löw and Uhrig, Phys. Rev. B 64, 024428 (2001). Dimerized and frustrated chain.

    H = J Σ_i {[1 + (-1)ⁱ δ] S_i·S_{i+1} + α S_i·S_{i+2}},  spin 1/2, Eq. (1), with J = 1.
High-temperature series per spin for the heat capacity C and for Tχ: through β¹⁰ for any
α and δ, and through β¹⁸ for α = 0.
"""
import json
import glc

cell = glc.unit_cell([2])
a = cell.add_site([0])
b = cell.add_site([1])

def series(alpha, delta, order):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1 + delta)
    model.add_exchange(b, a, [1], 1 - delta)
    if alpha:
        model.add_exchange(a, a, [1], alpha)
        model.add_exchange(b, b, [1], alpha)
    # With α there are more than the default limit of 100,000 clusters.
    calc = glc.high_temperature(model, order=order, symmetry=True,
                                limits={"max_clusters": 5_000_000})
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=4)
    # χ enters log Z as βχh²/2, so Tχ stops two orders before log Z.
    return {"alpha": alpha, "delta": delta, "C": result.heat_capacity().coefficients,
            "T chi": result.susceptibility("Sz").coefficients[1:]}

# The coefficient of βⁿ is a polynomial in α and δ of degree n. A shift by one site reverses
# δ, so only even powers of δ occur. That leaves 36 terms αⁱ δ²ʲ with i + 2j ≤ 10. They follow
# from 36 points: 11 values of α at the first δ, 9 at the second, and so on.
alphas = [0, 1, -1, 0.5, -0.5, 0.875, -0.875, 0.25, -0.25, 0.6875, -0.6875]
deltas = [0, 1.5, 0.875, 1.25, 0.5, 1.75]
general = [series(alpha, delta, order=12)
           for j, delta in enumerate(deltas) for alpha in alphas[:11 - 2*j]]

# For α = 0 ten values of δ fix the powers δ⁰ to δ¹⁸.
deltas = [0, 0.1875, 0.375, 0.5625, 0.875, 1.125, 1.75, 2.75, 5.5, 16]
unfrustrated = [series(0, delta, order=20) for delta in deltas]

with open("result.json", "w") as f:
    json.dump({"general": general, "unfrustrated": unfrustrated}, f)
