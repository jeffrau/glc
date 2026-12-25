"""Wang and Lee, Phys. Rev. B 29, 5156 (1984), Eqs. (1)-(14). Blume-Capel model.

On the fcc lattice, with S = 0, ±1,
    H = -J Σ_<ij> S_i S_j + Δ Σ_i S_i² - h Σ_i S_i.
The paper expands in K = βJ at fixed x = βΔ and fixed effective field y = β(h + 12JM), where M is
the magnetization. The coefficients depend on x and y only through b = <S> and c = <S²> of a
single spin. They are found here for three single spins:
    zero     Δ = h = 0, so b = 0 and c = 2/3
    doublet  S = ±1 only (Δ → -∞) at h = 0, so b = 0 and c = 1
    biased   weights 1, 1, 2 for S = -1, 0, 1, so b = 1/4 and c = 3/4
"""
import json
import glc
import glc.experimental as ex

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
site = cell.add_site([0, 0, 0])
data = {}

# b = 0. ln Z and kTχ = Σ_r <S_0 S_r> through K⁸, exactly. The paper also goes to K⁸.
model = glc.model(cell, spin=1)
model.add_exchange(glc.neighbours(cell), [[0, 0, 0], [0, 0, 0], [0, 0, -1]])
calc = glc.high_temperature(model, order=8, algorithm="abstract_graphs", arithmetic="rational")
calc.add_static_structure_factor({"S": glc.spin("z")})
result = calc.run(threads=8)
data["zero"] = {"log Z": [str(c) for c in result.log_partition().coefficients],
                "T chi": [str(c) for c in result.variance("S").coefficients]}

# The order counts two powers of β that belong to the field, so 10 gives kTχ through K⁸.
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
calc = ex.renormalized_high_temperature(model, order=10, arithmetic="rational")
calc.add_observable("S", glc.spin("z"))
result = calc.run()
data["doublet"] = {"log Z": [str(c) for c in result.log_partition().coefficients],
                   "T chi": [str(c) for c in result.susceptibility("S").coefficients[1:]]}

# b = 1/4, through K⁴. The bonds are -J (S_i - b)(S_j - b), as in Eq. (4) with b in place of M.
# Listing S = 1 twice doubles its weight.
states = [-1, 0, 1, 1]
fluctuation = [[states[i] - 1/4 if i == j else 0 for j in range(4)] for i in range(4)]
spin = glc.local_space([[0]*4]*4, {"S-b": fluctuation}, physical_spins=1)
model = glc.model(cell, sites={site: spin})
model.add_product(glc.neighbours(cell), "S-b", "S-b", -1)
calc = glc.high_temperature(model, order=4, symmetry=True)
calc.add_observable("S-b", glc.operator(site, "S-b"))
result = calc.run(threads=8)
data["biased"] = {"log Z": result.log_partition().coefficients,
                  "S-b": result.expectation("S-b").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
