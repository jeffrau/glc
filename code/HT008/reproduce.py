"""Schmidt, Lohmann and Richter, Phys. Rev. B 84, 104443 (2011), Appendices B and C.

    H = Σ_<ij> J_ij S_i·S_j
Series in β for the heat capacity and uniform susceptibility per spin. Appendix B treats the
square lattice of Fig. 5, with J1 along one axis, J1' along the other, and J2 and J2' on the
diagonals. Appendix C treats the nearest-neighbour pyrochlore lattice. Both give polynomials
in S(S + 1).
"""
import json
import glc

def expand(model, order, threads=8, **options):
    calc = glc.high_temperature(model, order=order, **options)
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run(threads=threads)
    return {"C": result.heat_capacity().coefficients,
            "chi": result.susceptibility("Sz").coefficients}

data = {}

# Appendix B for S = 1/2, with J1' = 1 and the other couplings 0. The lattice falls apart into
# chains. The printed formulas for J1 ≠ J1' stop at β⁵, well below this order.
cell = glc.unit_cell([1])
cell.add_site([0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
data["heisenberg_chain"] = expand(model, 15)

# J1 = J1' = 1 and J2 = J2' = 0.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
data["heisenberg_square"] = expand(model, 7, symmetry=True)

# J1 = J1' = 1 and J2 = J2' = 1/2. There are over 100,000 clusters. max_clusters adds a count limit to the
# workspace budget.
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange(glc.neighbours(cell, 2), 0.5)
data["j1j2_square"] = expand(model, 7, symmetry=True, limits={"max_clusters": 1_500_000})

# Appendix C. The paper stops at β⁸. For χ that takes order 9, since χ enters log Z as βχh²/2.
cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0], coordinates="fractional")
for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2]):
    cell.add_site(r)
for S in [0.5, 1, 1.5]:
    model = glc.model(cell, spin=S)
    model.add_exchange(glc.neighbours(cell), 1)
    options = {"symmetry": True}
    if S == 0.5:
        options["arithmetic"] = "rational"  # exact fractions, available for spin 1/2
    if S == 1.5:
        # Each of the five threads needs more than its share of the default 8 GiB.
        options["limits"] = {"max_local_workspace_bytes": 30 * 2**30}
    data[f"pyrochlore_S{S}"] = expand(model, 9, threads=5, **options)

with open("result.json", "w") as f:
    json.dump(data, f, default=str)  # writes fractions as text
