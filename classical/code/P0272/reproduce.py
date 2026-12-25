"""Reed, J. Phys. C 11, L979 (1978), Table 1. Spin glass of n-component unit vectors.

    H = Σ_<ij> J_ij S_i·S_j  on the d-dimensional hypercubic lattice,
with independent Gaussian J_ij of mean 0 and variance 1. The table gives the susceptibility
χ_q = (1/N) Σ_ij [<S_i·S_j>²] through β¹⁰, where [ ] is the average over the J_ij. The order
parameter q that Eq. (3) subtracts is zero at high temperature.

At this order only two parts of the lattice are needed, a single bond and a square
(see compare.py). GLC gives their correlations for J_ij = 1 or -1, as exact series in β.
"""
import json
import glc
import glc.experimental as ex

data = {}
for n in range(1, 10):  # The coefficients in Table 1 are polynomials of degree 8 in n.
    spin = glc.classical_spin(n)

    # One bond with J = -1. The square of its correlation is the same for J = 1.
    model = glc.model()
    a, b = model.add_spin(spin), model.add_spin(spin)
    model.add_exchange(a, b, [0], -1)
    log_Z = glc.high_temperature(model, order=10, arithmetic="rational").run().log_partition(per="cell")
    data[n] = {"bond": [str(c) for c in log_Z.coefficients]}

    # A square with an even or an odd number of bonds with J = 1. Reversing spins moves
    # signs around the square, so only the sign of the product of the four J matters.
    for name, sign in [("even", 1), ("odd", -1)]:
        model = glc.model()
        corners = [model.add_spin(spin) for _ in range(4)]
        for i in range(3):
            model.add_exchange(corners[i], corners[i+1], [0], -1)
        model.add_exchange(corners[3], corners[0], [0], -sign)
        calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
        log_Z = calc.run(threads=8).log_partition(per="cell")

        # <S_0·S_2> across the diagonal. One power of β belongs to its source, so order 9
        # gives it through β⁸.
        diagonal = model.add_exchange(corners[0], corners[2], [0], 0)
        calc = ex.renormalized_high_temperature(model, order=9, arithmetic="rational")
        calc.add_observable("S0.S2", glc.bond_operator(diagonal.bond, 1))
        correlation = calc.run(threads=8).expectation("S0.S2", per="cell")

        data[n][name] = {"log Z": [str(c) for c in log_Z.coefficients],
                         "S0.S2": [str(c) for c in correlation.coefficients]}

with open("result.json", "w") as f:
    json.dump(data, f)
