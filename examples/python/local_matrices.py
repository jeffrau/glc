"""A two-level system with oriented complex hopping and its adjoint."""
import glc


def chain():
    m = glc.model()
    a = m.add_local([[0, 0], [0, 2]], {
        "create": [[0, 0], [1, 0]],
        "destroy": [[0, 1], [0, 0]],
    })
    m.add_product(a, "create", a, "destroy", [1], .25j)
    m.add_product(a, "destroy", a, "create", [1], -.25j)
    return m


if __name__ == "__main__":
    m = chain()
    calc = glc.local_product(m, order=3)
    calc.add_excitations()
    r = calc.run()
    for q in ([.25], [-.25]):
        branch, = r.branches(q)
        print(q, list(branch.energy.coefficients))
    thermal = glc.high_temperature(m, order=4).run()
    print("log Z per cell", thermal.log_partition(per="cell").coefficients)
    print("Heat capacity per cell", thermal.heat_capacity(per="cell").coefficients)
