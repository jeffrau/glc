"""Spin-half alternating chain, triplet poles at momentum pi per strong dimer."""
import glc


def alternating_chain():
    cell = glc.unit_cell([1])
    left, right = cell.add_site([0]), cell.add_site([.5])
    m = glc.model(cell, spin=0.5)
    m.add_exchange(left, right, [0], 1)
    m.add_exchange(right, left, [1], 1)
    return m


if __name__ == "__main__":
    probes = {"sz": glc.spin("z")}
    q = [[.5]]
    m = alternating_chain()
    calc = glc.local_product(m, blocks=[m.cell.sites], order=4)
    calc.add_two_particle(momenta=q)
    calc.add_dynamical_structure_factor(probes)
    calc.add_static_structure_factor(probes, momenta=q)
    r = calc.run()
    print("static_structure", r.series("static_structure_q0_probe0").coefficients)
    print("one_particle_weight", r.one_particle_weight("sz", momentum=q[0]).coefficients)
    print("two_particle_weight", r.series("two_particle_weight_q0_probe0").coefficients)
    point, = r.pair_weight_series(q)
    total = point.total_weight("sz")
    print("Pair weight through order", total.order, list(total.coefficients))
    for parity in ("odd", "even"):
        point, = r.pair_bound_series(q, mesh=64, relative_parity=parity,
                                     flavor_exchange="antisymmetric")
        for pole in point.bound_states:
            print(parity, "separation, energy", list(pole.energy.coefficients))
            print("Sz weight per spin", list(pole.weight("sz").coefficients))
