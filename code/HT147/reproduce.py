"""Tucker and Walls, Solid State Commun. 15, 1141 (1974). Isotropic Heisenberg paramagnet.

    H = -½ Σ_mn J(R_mn) S_m·S_n,  Eq. (6), so each bond has -J(R) S_m·S_n.
Sixth frequency moment of the relaxation-shape function F(k, ω) at infinite temperature. As a
Fourier series it is Σ_r exp(ik·r) M_6(r)/M_0(0), where
    M_n(r) = <Sᶻ_0 [H, [H, ... Sᶻ_r]]>  (n commutators).
Calculated for the fcc lattice with nearest-neighbour exchange, which has triangles, and for
a chain with first and second neighbour exchange. Here J = 2 between nearest neighbours.
"""
import json
import glc

fcc = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
fcc.add_site([0, 0, 0])
chain = glc.unit_cell([1])
chain.add_site([0])

# Separations r. On the fcc lattice xyz is in units of half the cube edge.
fcc_separations = ["000", "110", "200", "211", "220", "222", "310", "321", "330"]
# Second neighbour exchange of the chain divided by J.
chains = {"line": 0, "line+.5": 0.5, "line-.5": -0.5, "line+1": 1}

def sixth_moment(model, separations):
    calc = glc.frequency_moments(model, order=6)
    calc.add_observable("Sz", glc.spin("z"))
    result = calc.run()
    M0 = result.frequency_correlation("Sz")[0].real
    return {name: result.frequency_correlation("Sz", delta=delta)[6].real / M0
            for name, delta in separations.items()}

data = {}
for S in [0.5, 1, 1.5]:
    model = glc.model(fcc, spin=S)
    model.add_exchange(glc.neighbours(fcc), -2)
    cells = {}
    for name in fcc_separations:
        x, y, z = map(int, name)
        cells[name] = [(y+z-x)//2, (x+z-y)//2, (x+y-z)//2]  # in lattice vectors
    data[f"{S},fcc"] = sixth_moment(model, cells)

    for name, ratio in chains.items():
        model = glc.model(chain, spin=S)
        model.add_exchange(glc.neighbours(chain), -2)
        if ratio:
            model.add_exchange(glc.neighbours(chain, shell=2), -2*ratio)
        # Every bond between 0 and r acts at least twice, so six commutators reach three bonds.
        data[f"{S},{name}"] = sixth_moment(model, {r: [r] for r in range(7 if ratio else 4)})

with open("result.json", "w") as f:
    json.dump(data, f)
