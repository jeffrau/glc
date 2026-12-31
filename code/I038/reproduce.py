"""Oitmaa, J. Phys.: Condens. Matter 30, 155801 (2018). Heisenberg antiferromagnet on the
diamond lattice, with nearest neighbours <ij> and J = 1.

Table 1, spin 1/2 at zero temperature. Energy and staggered moment per spin of
    H = J Σ_<ij> [Sᶻ_i Sᶻ_j + λ (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j)],  Eq. (1),
expanded in λ about the Néel state, to order λ¹².

Tables 2-4, spins 1/2, 1 and 3/2 at high temperature. Series in β for
    H = J Σ_<ij> S_i·S_j - h Σ_i Sᶻ_i - h_s Σ_i η_i Sᶻ_i,  Eq. (10),  η = ±1 on the two sublattices:
ln Z and the susceptibilities to h and h_s, per spin. The paper goes to order 14 for spin
1/2, 12 for spin 1 and 10 for spin 3/2.
"""
import json
import glc

cell = glc.unit_cell([0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0])
cell.add_site([0, 0, 0])
cell.add_site([1/4, 1/4, 1/4])
uniform = glc.spin("z", weights=[1, 1])
staggered = glc.spin("z", weights=[1, -1])

def heisenberg(spin):
    model = glc.model(cell, spin=spin)
    model.add_exchange(glc.neighbours(cell), 1)
    return model

# The tables print 12 to 16 digits, so the arithmetic is rational, or 34 digits for spin 3/2. We set a
# separate cluster count limit for each calculation.
calc = glc.ising(heisenberg(1/2), axes=[[0, 0, 1], [0, 0, -1]], order=12, algorithm="sites",
                 symmetry=True, arithmetic="rational", limits={"max_clusters": 250_000})
calc.add_observable("M", staggered)
result = calc.run(threads=8)
data = {"ground": {"e": result.energy.coefficients_text,
                   "M": result.expectation("M").coefficients_text}}

# The order counts two powers of β that belong to the field. Order n gives ln Z to βⁿ,
# and the susceptibility times temperature to βⁿ⁻².
for name, spin, order in [("half", 1/2, 16), ("one", 1, 12), ("three", 3/2, 8)]:
    if spin == 3/2:
        method = {"arithmetic": "quad", "symmetry": True}
    else:
        method = {"arithmetic": "rational", "algorithm": "abstract_graphs"}
    calc = glc.high_temperature(heisenberg(spin), order=order,
                                limits={"max_clusters": 12_000_000}, **method)
    calc.add_expectation({"uniform": uniform, "staggered": staggered})
    calc.add_susceptibility("uniform")
    calc.add_susceptibility("staggered")
    result = calc.run(threads=8)
    data[name] = {}
    for key, series in [("ln Z", result.log_partition()),
                        ("chi", result.susceptibility("uniform")),
                        ("chi_s", result.susceptibility("staggered"))]:
        c = series.coefficients_decimal if spin == 3/2 else series.coefficients
        data[name][key] = [str(x) for x in c]

# Fig. 3. Five steps on each leg, in conventional units of 2π/a.
path = [[0,0,0], [0,1,0], [1/2,1,0], [3/4,3/4,0], [0,0,0],
        [1/2,1/2,1/2], [1/4,1,1/4], [1/2,1,0], [1/2,1/2,1/2], [3/4,3/4,0]]
points = [[a+(b-a)*i/5 for a,b in zip(u,v)] for u,v in zip(path,path[1:])
          for i in range(5)] + [path[-1]]
q = [[(y+z)/2, (x+z)/2, (x+y)/2] for x,y,z in points]
calc = glc.ising(heisenberg(1/2), axes=[[0,0,1], [0,0,-1]], order=12, symmetry=True)
calc.add_excitations()
bands = calc.run(threads=6).band_branches(q)
data["magnon"] = [b["branches"][0]["energy"][::2] for b in bands]

with open("result.json", "w") as f:
    json.dump(data, f)
