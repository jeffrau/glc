"""An antiunitary exchange of lattice axes. Runs even without spglib."""
from fractions import Fraction
import glc


def model():
    m = glc.model(glc.unit_cell([1, 0], [0, 1]), field=[0, 0, 3])
    s = m.add_spin(spin=Fraction(1, 2))
    m.add_exchange(s, s, [1, 0], [[1, .375, 0], [-.375, 1, 0], [0, 0, 0]])
    m.add_exchange(s, s, [0, 1], [[1, -.375, 0], [.375, 1, 0], [0, 0, 0]])
    swap = dict(name="exchange axes and conjugate", antiunitary=True,
                rotation=[[0, 1, 0], [1, 0, 0], [0, 0, 1]],
                spin=[[1, 0, 0], [0, -1, 0], [0, 0, 1]])
    calc = glc.local_product(m, order=3, symmetry=dict(
        enabled=True, action="explicit", generators=[swap],
        require_reduction=True, antiunitary=True))
    calc.add_excitations(momenta=[[.25, 0], [-.25, 0]])
    return calc.request()


if __name__ == "__main__":
    cfg = model()
    print("Lattice maps", glc.symmetry(cfg)["distinct_lattice_maps"])
    print("Energies", [b["energies"][0] for b in glc.run(cfg)["bands"]])  # 4.375, 3.625
