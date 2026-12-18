"""Inferring a half-cell translation accompanied by a spin rotation."""
from fractions import Fraction
import glc
import numpy as np


def staggered(q=2, order=3, local=False, thermal=False, phase=np.pi):
    """Alternating rank-q operators with a common field and isotropic exchange."""
    a = np.array(glc.spin_tensor(spin=Fraction(q, 2), rank=q, q=q))
    h = [.17*(z*a + z.conjugate()*a.T.conj()) for z in (1., np.exp(1j*phase))]
    field = [0, 0, 0 if thermal else 2]
    cell = glc.unit_cell(*np.diag([1, 2, 3]), dimension=1)
    x, y = cell.add_site([0]), cell.add_site([.5])
    m = glc.model(cell, spin=Fraction(q, 2), field=field)
    m.set_onsite(x, h[0])
    m.set_onsite(y, h[1])
    m.add_exchange(glc.neighbours(cell), .23)
    options = dict(order=order, symmetry=dict(enabled=True, action="spin_space"),
                   limits=dict(max_states=4096))
    if thermal:
        calc = glc.high_temperature(m, backend="local" if local else "spin", **options)
    else:
        calc = glc.local_product(m, **options) if local else glc.high_field(m, **options)
    return calc.request()


if __name__ == "__main__":
    h = .17*np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    print("Rank-two components, q = -2,...,2", glc.spin_multipoles(h)[2])
    group = glc.symmetry(staggered())
    for op in group["operations"]:
        if op["basis_map"] == [1, 0]:
            print("Spin map for a sublattice exchange")
            print(np.round(op["spin"], 10))
            break
