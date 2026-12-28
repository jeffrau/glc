"""Spin-one dimers on a square bilayer. The strong rung exchange sets the unit."""
import math

import glc


def bilayer(spin=1):
    cell = glc.unit_cell([1, 0], [0, 1])
    a, b = cell.add_site([0, 0, -.25]), cell.add_site([0, 0, .25])
    m = glc.model(cell, spin=spin)
    # Rungs have length 1/2. In-plane neighbours have length 1.
    m.add_exchange(glc.neighbours(cell), 1)
    m.add_exchange(glc.neighbours(cell, shell=2), 1)
    return m


if __name__ == "__main__":
    m = bilayer()
    calc = glc.local_product(m, blocks=[m.cell.sites], block_origins=[[0, 0, 0]],
                             order=4, limits=dict(worker_batch_size=256))
    calc.add_excitations()
    calc.add_static_response(glc.spin("z", weights=[1, -1]), wavevector=[.5, .5])
    r = calc.run()
    band, = r.branches([.5, .5], direction=[1, 0])
    gap = list(band.energy.coefficients)
    curvature = band.curvature.coefficients
    # The expansion variable is J_layer / J_rung. Curvature uses fractional q.
    c2 = [math.fsum(gap[j]*curvature[k-j] for j in range(k+1)) / (2*math.pi)**2
          for k in range(len(gap))]
    print("Triplet gap", gap)
    print("Squared velocity", c2)
    print("Staggered susceptibility per spin", r.static_response().susceptibility.coefficients)
