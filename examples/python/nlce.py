"""Thermal and ground-state NLCE for a spin-half antiferromagnet. All energies in units of J."""
import argparse
import glc
from glc import experimental as ex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=["sites", "bonds", "cells", "rectangles", "triangles"],
                        default="sites", help="triangles selects kagome, all other choices use the square lattice")
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--plan", action="store_true", help="inspect the geometry without ED")
    parser.add_argument("--ground-state", action="store_true",
                        help="use the polarized ground state in a field h/J=5")
    parser.add_argument("--save")
    args = parser.parse_args()

    if args.scheme == "triangles":
        cell = glc.unit_cell([1, 0], [.5, .75**.5], coordinates="fractional")
        for p in [[0, 0], [.5, 0], [0, .5]]:
            cell.add_site(p)
        links = glc.neighbours(cell)
        scheme = ex.simplices(3, bonds=links)
    else:
        cell = glc.unit_cell([1, 0], [0, 1])
        cell.add_site([0, 0])
        links = glc.neighbours(cell)
        scheme = getattr(ex, args.scheme)()

    model = glc.model(cell, spin=.5, field=[0, 0, 5 if args.ground_state else 0])
    model.add_exchange(links, 1)
    grid = dict(ground_state=True) if args.ground_state else dict(temperatures=[1, 2, 4])
    calc = ex.nlce(model, order=args.order, expansion=scheme, **grid)
    if args.ground_state:
        calc.add_expectation({"z": glc.spin("z"), "x": glc.spin("x")})
        calc.add_susceptibility("x")
    else:
        calc.add_observable("z", glc.spin("z"))
    if args.plan:
        result = calc.plan(threads=args.threads)
        print(result)
    elif args.ground_state:
        result = calc.run(threads=args.threads)
        print("order       E/J          Mz          J*chi_x")
        for n, u, mz, chi in zip(result.orders, result.energy.values, result.expectation("z").values,
                                  result.susceptibility("x").values):
            print(f"{n:5d} {u[0]:12.8f} {mz[0]:12.8f} {chi[0]:12.8f}")
    else:
        result = calc.run(threads=args.threads)
        print("order     T/J            E/J             Cv          J*chi")
        for n, u, cv, chi in zip(result.orders, result.energy.values, result.heat_capacity().values,
                                 result.susceptibility("z").values):
            for row in zip(result.temperatures, u, cv, chi):
                print(f"{n:5d} {row[0]:7.3f} {row[1]:14.9f} {row[2]:14.9f} {row[3]:14.9f}")
    if args.save:
        result.save(args.save)


if __name__ == "__main__":
    main()
