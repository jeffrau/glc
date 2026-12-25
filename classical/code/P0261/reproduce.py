"""Oitmaa and Enting, J. Phys.: Condens. Matter 18, 10931 (2006), Appendix A.

Mixed-spin Ising model on the square lattice, Eq. (1),
    H = -J Σ_<ij> σ_i S_j - D Σ_j S_j²,  σ = ±1 on sublattice A,  S = 1, 0, -1 on sublattice B.
High-temperature series in K = βJ at fixed βD for the free energy and the susceptibility.
"""
import json
import glc
import glc.experimental as ex

data = {}

# Appendix A gives each coefficient as a polynomial in p = <S²> of a free B site.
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

with open("result.json", "w") as f:
    json.dump(data, f)
