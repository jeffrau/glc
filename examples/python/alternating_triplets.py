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
    probes = {"sz": glc.spin([0, 0, 1])}
    q = [[.5]]
    m = alternating_chain()
    calc = glc.local_product(m, blocks=[m.cell.sites], order=4)
    calc.add_two_particle(momenta=q)
    calc.add_dynamical_structure_factor(probes)
    calc.add_static_structure_factor(probes, momenta=q)
    r = calc.run()
    for name in ("static_structure", "one_particle_weight", "two_particle_weight"):
        print(name, r.series(name + "_q0_probe0").coefficients)
    point, = r.pair_weight_series(q)
    print("Pair weight through order", point["known_order"],
          [t[0][0][0] for t in point["total_tensor_series"]])
    for parity in ("odd", "even"):
        point = r.pair_bound_series(q, mesh=64, relative_parity=parity,
                                    flavor_exchange="antisymmetric")[0]
        for shell in point["shells"]:
            for pole in shell["poles"]:
                if pole["status"] == "bound":
                    print(parity, "separation, energy", pole["energy"])
                    print("Sz weight per spin", [t[0][0][0] for t in pole["tensor"]])
