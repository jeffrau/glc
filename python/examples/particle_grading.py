"""Automatic axial grading and an explicit number matrix in the physical basis."""
from fractions import Fraction
import math

import glc


def axial(order=4):
    return {
        "model": {"name": "Spin-one chain with axial anisotropy", "dimension": 1,
                  "field": [0, 0, 4], "sites": [{"spin": 1,
                  "onsite": [[-1, 0, 0], [0, 0, 0], [0, 0, -1]]}],
                  "bonds": [{"a": 0, "b": 0, "delta": [1],
                             "J": [[1, 0, 0], [0, 1, 0], [0, 0, 0]]}]},
        "expansion": {"kind": "high_field", "two_particle": True, "order": order,
                      "momenta": [[0], [.25], [.5]]},
        "dynamics": {"probes": [{"kind": "onsite", "name": "Q",
                      "matrices": [[[0, 0, 1], [0, 0, 0], [1, 0, 0]]]}]},
        "limits": {"max_states": 4096},
    }


def rhombic(order=6):
    # The off-diagonal element is i*0.55. The number operator shares
    # eigenvectors with H0 and puts the unmixed m=0 state at grade one.
    h, e, d = 3., .55, -.8
    radius = math.hypot(h, e)
    number = [[1-h/radius, 0, [0, e/radius]],
              [0, 1, 0], [[0, -e/radius], 0, 1+h/radius]]
    return {
        "model": {"name": "Mixed spins in a rhombic crystal field", "dimension": 1,
                  "field": [0, 0, h], "sites": [
                      {"spin": 1, "onsite": [[d, 0, [0, e]], [0, 0, 0], [[0, -e], 0, d]]},
                      {"spin": Fraction(1, 2), "position": [.5],
                       "g": [[1, 0, 0], [0, 1, 0], [0, 0, .82]]}],
                  "bonds": [{"a": 0, "b": 1, "delta": [0],
                             "J": [[-.31, .13, .21], [-.04, -.27, .09], [.14, -.23, -.45]]}]},
        "expansion": {"kind": "high_field", "two_particle": True, "order": order,
                      "particle_grading": [{"number": number}, "auto"], "momenta": [[0]]},
        "observable": {"kind": "spin", "name": "Mz", "direction": [0, 0, 1]},
        "dynamics": {"probes": [{"kind": "spin", "name": "Sz", "direction": [0, 0, 1]},
                                {"kind": "spin", "name": "Sy", "direction": [0, 1, 0]}]},
    }


if __name__ == "__main__":
    for cfg in (axial(), rhombic()):
        result = glc.run(cfg)
        print(result["model"])
        for site in result.two_particle.particle_grading:
            print(site["source"], "gaps by grade", site["gaps"],
                  "bare interaction", site["double_interaction"])
        print("Pair weight", result.series("two_particle_weight_q0_probe0").coefficients)
    # The explicit example emits a warning. Check the eigenstate assignments
    # in result.two_particle.particle_grading before using its spectra.
