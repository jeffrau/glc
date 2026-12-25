"""Bogolyubov, J. Sov. Math. 23, 2379 (1983), Appendix. Ising model in a magnetic field h.

    Z = Tr exp(x Σ_<ij> σ_i σ_j + a Σ_i σ_i),  σ = ±1,  x = J/kT,  a = h/kT,
where <ij> runs over the interacting pairs, each counted once, Eq. (1). High-temperature
series for w = ln Z per site, in powers of both x and a.
"""
import json
import glc
import glc.experimental as ex

sc = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
bcc = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
lattices = {
    "fcc-1": (fcc, 1),  # first neighbours
    "bcc-2": (bcc, 2),  # first and second neighbours, with the same coupling
    "fcc-2": (fcc, 2),
    "sc-2": (sc, 2),
}
data = {}
for name, (vectors, shells) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    for shell in range(1, shells+1):
        model.add_exchange(glc.neighbours(cell, shell=shell), -1)

    # The order is the highest total power of x and a. The paper goes to x⁹ α¹⁸ for fcc-1 and
    # x⁸ α¹⁶ for the others. Here the terms xⁿ αᵐ with n + m ≤ 16 and m ≤ 10 are compared.
    calc = ex.renormalized_high_temperature(model, order=16, field_order=10, arithmetic="rational")
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    # ∂ʲw/∂aʲ at a = 0 as a series in x. GLC's series starts with j powers of 1/T for the field.
    data[name] = {0: [str(c) for c in result.log_partition().coefficients]}
    for j in range(2, 11, 2):
        data[name][j] = [str(c) for c in result.field_derivative("σ", j).coefficients[j:]]

with open("result.json", "w") as f:
    json.dump(data, f)
