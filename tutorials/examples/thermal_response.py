"""Magnetic, staggered and bond responses of a two-sublattice spin chain."""
import argparse
import glc


def calculation(order=6):
    chain = glc.load_example("anisotropic_chain")["model"]
    m = glc.model(name=chain["name"], field=chain["field"])
    a, b = [m.add_spin(**site) for site in chain["sites"]]
    inside, outside = chain["bonds"]
    link = m.cell.bond(a, b, [0])
    m.add_exchange(link, inside["J"])
    m.add_exchange(b, a, [1], outside["J"])

    calc = glc.high_temperature(m, order=order)
    # M = sum_i mu_B g_i S_i, Lz = S_A^z - S_B^z, B = S_A dot S_B in each cell.
    calc.add_observable({
        **glc.cartesian_moments(),
        "Lz": glc.spin([0, 0, 1], weights={a: 1, b: -1}),
        "B": glc.bond_operator(link, 1),
    })
    return calc


def request(order=6):
    return calculation(order).request()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--save")
    args = parser.parse_args()
    r = calculation(args.order).run()
    beta = 0.05
    print("Truncated series per spin at beta =", beta)
    print("log Z order", r.log_partition().order,
          "energy and response order", r.expectation("Mx").order)
    print("Energy", r.energy.evaluate(beta))
    for name in r.observable_names:
        print(name, r.expectation(name).evaluate(beta))
    print("Magnetic susceptibility (x, y, z)")
    for row in r.susceptibility_tensor(["Mx", "My", "Mz"]):
        print(" ".join(f"{s.evaluate(beta): .8f}" for s in row))
    print("d<B>/dH_z", r.susceptibility("B", "Mz").evaluate(beta))
    print("Staggered spin susceptibility coefficients", r.susceptibility("Lz").coefficients)
    if args.save:
        r.save(args.save)
