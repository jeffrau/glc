"""Bogolyubov, Brattsev, Vasil'ev, Korzhenevskii and Radzhabov,
Theor. Math. Phys. 26, 230 (1976), Table 1.

Ising model in a magnetic field h, Eq. (1),
    Z = Tr exp(x Σ_<ij> μ_i μ_j + a Σ_i μ_i),  μ = ±1,  x = βε,  a = βh,
where <ij> runs over the interacting pairs, each counted once. High-temperature series
for w = ln Z per site, in powers of both x and a.
"""
import json
import glc
import glc.experimental as ex

sc = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
bcc = [[-1, 1, 1], [1, -1, 1], [1, 1, -1]]
fcc = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]

# The paper goes to x⁸ a¹⁶. The order here is the highest total power of x and a.
lattices = {
    "cub 1": (sc, 1, 22),   # nearest neighbours
    "bcc 1": (bcc, 1, 20),
    "fcc 1": (fcc, 1, 16),
    "cub 2": (sc, 2, 16),   # first and second neighbours, with the same coupling
}
data = {}
for name, (vectors, shells, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    model = glc.model(cell, spin=glc.classical_ising())
    for shell in range(1, shells+1):
        model.add_exchange(glc.neighbours(cell, shell=shell), -1)

    # Only cub 1 has more clusters than the default limit of 100,000.
    calc = ex.renormalized_high_temperature(model, order=order, field_order=order,
                                            arithmetic="rational",
                                            limits={"max_clusters": 3_000_000})
    calc.add_observable("μ", glc.spin("z"))
    result = calc.run(threads=8)
    # ∂ʲw/∂aʲ at a = 0 as a series in x. GLC's series starts with j powers of 1/T for the field.
    data[name] = {0: [str(c) for c in result.log_partition().coefficients]}
    for j in range(2, order+1, 2):
        data[name][j] = [str(c) for c in result.field_derivative("μ", j).coefficients[j:]]

with open("result.json", "w") as f:
    json.dump(data, f)
