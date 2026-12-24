"""Fig. 2(b). Unit field along x and uniform Dz on clockwise kagome bonds."""
import glc
import numpy as np

axes = np.array([[2., 0.], [1., np.sqrt(3)]])
basis = np.array([[0., 0.], [.5, 0.], [0., .5]])
cell = glc.unit_cell(*axes.tolist(), coordinates="fractional")
sites = [cell.add_site(p.tolist()) for p in basis]
model = glc.model(cell, spin=.5, field=[1, 0, 0])
J, D = .1, .01 / np.sqrt(2)
for i, j in [(0, 2), (2, 1), (1, 0)]:
    d = basis[j] - basis[i]
    for sign in (1, -1):
        x, y = sign * d @ axes
        X, Y, Z = -D*y, D*x, D
        shift = ((sign-1)*d).astype(int).tolist()
        model.add_exchange(sites[i], sites[j], shift, [[J,Z,-Y], [-Z,J,X], [Y,-X,J]])

calc = glc.high_field(model, order=13, algorithm="virtual")
calc.add_excitations()
calc.run(threads=4).save("result.json")
