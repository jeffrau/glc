"""Bound pair about the longitudinal Ising limit of an easy-axis chain."""
import glc


def configuration(order=4):
    m = glc.model(name="Easy-axis ferromagnet", field=[0, 0, 2])
    a = m.add_spin(.5)
    bond = m.cell.bond(a, a, [1])
    m.add_exchange(bond, [[-.6, 0, 0], [0, -.6, 0], [0, 0, -1]])
    source = glc.bond_operator(bond, [[1, 0, 0], [0, -1, 0], [0, 0, 0]])

    calc = glc.ising(m, axes={a: [0, 0, 1]}, order=order, limits={"max_states": 2048})
    calc.add_two_particle(momenta=[[.173]])
    calc.add_dynamical_structure_factor({"B": source})
    return calc.request()


if __name__ == "__main__":
    result = glc.run(configuration())
    for p in result.pair_bound_series([[0], [.173], [.5]], mesh=32):
        pole, = p.bound_states
        print(p["q"], "pair energy", list(pole.energy.coefficients))
        print("bond weight", list(pole.weight("B").coefficients))
