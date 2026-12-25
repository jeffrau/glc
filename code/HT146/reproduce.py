"""Tucker, J. Phys. C 11, 3281 (1978). Paramagnet with first and second neighbour exchange.

    H = -½ Σ_mn J(R_mn) S_m·S_n,
Eq. (1) without dilution, so each bond has -J(R) S_m·S_n. J(R) is J for first and GJ for second
neighbours. Here J = 1 and S = 1/2.
Moments of the spin correlation function at infinite temperature, on the sc and fcc lattices,
    M_n = Σ_r exp(ik·r) <Sᶻ_0 [H, [H, ... Sᶻ_r]]>  (n commutators).
"""
import json
import glc

# Lattice vectors in units of the cube edge.
lattices = {
    "sc":  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "fcc": [[0, 1/2, 1/2], [1/2, 0, 1/2], [1/2, 1/2, 0]],
}
data = {}
for lattice, vectors in lattices.items():
    cell = glc.unit_cell(*vectors)
    cell.add_site([0, 0, 0])
    for G in [0, 0.4, 0.8, 2]:
        model = glc.model(cell, spin=0.5)
        model.add_exchange(glc.neighbours(cell), -1)
        model.add_exchange(glc.neighbours(cell, shell=2), -G)
        calc = glc.frequency_moments(model, order=4)
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run()
        # k = 2π (h, h, h) in units of the inverse cube edge, up to the zone boundary h = 1/2.
        # On both lattices k·a = 2πh for each lattice vector a.
        for h in [0.05, 0.125, 0.25, 0.375, 0.5]:
            M = result.frequency_moments("Sz", momentum=[h, h, h]).real
            data[f"{lattice},{G},{h}"] = {"M0": M[0], "M2": M[2], "M4": M[4]}

with open("result.json", "w") as f:
    json.dump(data, f)
