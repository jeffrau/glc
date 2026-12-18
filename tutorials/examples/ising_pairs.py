"""Bound pair about the longitudinal Ising limit of an easy-axis chain."""
from fractions import Fraction
import glc


def configuration(order=4):
    return {
        "model": {"name": "Easy-axis ferromagnet", "dimension": 1,
                  "field": [0, 0, 2], "sites": [{"spin": Fraction(1, 2)}],
                  "bonds": [{"a": 0, "b": 0, "delta": [1],
                             "J": [[-.6, 0, 0], [0, -.6, 0], [0, 0, -1]]}]},
        "expansion": {"kind": "ising", "reference_axes": [[0, 0, 1]],
                      "two_particle": True, "order": order, "momenta": [[.173]]},
        "dynamics": {"probes": [{"kind": "bond", "name": "B", "bond_indices": [0],
                                "tensor": [[1, 0, 0], [0, -1, 0], [0, 0, 0]]}]},
        "limits": {"max_states": 2048},
    }


if __name__ == "__main__":
    result = glc.run(configuration())
    for p in result.pair_bound_series([[0], [.173], [.5]], mesh=32):
        pole, = p.bound_states
        print(p["q"], "pair energy", list(pole.energy.coefficients))
        print("bond weight", list(pole.weight("B").coefficients))
