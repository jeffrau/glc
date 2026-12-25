"""Oitmaa and Enting, J. Phys.: Condens. Matter 18, 10931 (2006), Appendices A to C.

Mixed-spin Ising model on the square lattice, Eq. (1),
    H = -J Σ_<ij> σ_i S_j - D Σ_j S_j²,  σ = ±1 on sublattice A,  S = 1, 0, -1 on sublattice B.
High-temperature series in K = βJ at fixed βD for the free energy and the susceptibility, and
low-temperature series in u = exp(-2K) with y = exp(-βD) for the free energy and magnetizations.
"""
import json
import numpy as np
import glc
import glc.experimental as ex

data = {}

# High temperature. Appendix A gives each coefficient as a polynomial in p = <S²> of a free B site.
# At p = 1 there is no S = 0 and every site has a sign. One site per cell is enough, because even
# powers of K link equal sublattices and odd powers link opposite ones (see compare.py).
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
# The order counts two powers of K that belong to the field, so 18 gives the susceptibility to K¹⁶.
calc = ex.renormalized_high_temperature(model, order=18, arithmetic="rational")
calc.add_observable("s", glc.spin("z"))
result = calc.run(threads=8)
# χ starts with a factor β. Without it, the coefficients are those of kTχ.
data["p=1"] = {"log Z": [str(c) for c in result.log_partition().coefficients],
               "chi": [str(c) for c in result.susceptibility("s").coefficients[1:]]}

# At p = 1/2 the B site is S = s_1 + s_2 with two spins 1/2. The A site is σ = 2 s.
# The measured moment is σ/2 + S, the paper's choice for the uniform field. Here K¹⁰ is reached.
cell = glc.unit_cell([1, 1], [1, -1])
A = cell.add_site([0, 0])
B1 = cell.add_site([1, 0])
B2 = cell.add_site([1, 0])
model = glc.model(cell, spin=0.5)
for neighbour in ([0, 0], [-1, 0], [0, -1], [-1, -1]):
    for B in (B1, B2):
        model.add_exchange(A, B, neighbour, [[0, 0, 0], [0, 0, 0], [0, 0, -2]])
calc = glc.high_temperature(model, order=10, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"moment": glc.spin("z")})
result = calc.run(threads=8)
data["p=1/2"] = {"log Z": [str(c) for c in result.log_partition(per="cell").coefficients],
                 "chi": [str(c) for c in result.variance("moment", per="cell").coefficients]}

# Low temperature. Measured from the state with all spins up, with n = 1 - σ and m = 1 - S,
#     H = -J Σ_<ij> n_i m_j + 4J Σ_i n_i + Σ_j [4J m_j + D (1 - S_j²)] + constant.
# A site that is up has n = 0 or m = 0 and does not act on its neighbours. So a cluster of k sites
# contributes only when none of them is up. For six or more connected sites this costs u¹⁰ or more, so
# the clusters of up to five sites give the series through u⁹. compare.py separates the powers of u
# and y by a fit to 40 values of u and 12 of y. The energies below are multiplied by β.
cell = glc.unit_cell([1, 1], [1, -1])
A = cell.add_site([0, 0])
B = cell.add_site([1, 0])
data["low T"] = {"u": [], "y": [], "log Z": [], "1 - sigma": [], "1 - S": []}
for y in np.arange(1, 13)/4:
    for u in np.linspace(0, 0.25, 41)[1:]:
        K, beta_D = -np.log(u)/2, -np.log(y)
        model = glc.model(cell, sites={
            A: glc.local_space(np.diag([0, 8*K]), {"n": np.diag([0, 2])}),                  # σ = 1, -1
            B: glc.local_space(np.diag([0, 4*K + beta_D, 8*K]), {"m": np.diag([0, 1, 2])})  # S = 1, 0, -1
        })
        for neighbour in ([0, 0], [-1, 0], [0, -1], [-1, -1]):
            model.add_product(A, "n", B, "m", neighbour, -K)
        calc = glc.nlce(model, expansion=glc.sites(), order=5, betas=[1])
        calc.add_expectation({"1 - sigma": glc.operator(A, "n"), "1 - S": glc.operator(B, "m")})
        result = calc.run()
        data["low T"]["u"].append(u)
        data["low T"]["y"].append(y)
        data["low T"]["log Z"].append(result.log_partition(per="cell").values[-1][0])
        for name in ("1 - sigma", "1 - S"):
            data["low T"][name].append(result.expectation(name, per="cell").values[-1][0].real)

with open("result.json", "w") as f:
    json.dump(data, f)
