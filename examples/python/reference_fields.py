"""Longitudinal pair response of a honeycomb XXZ magnet at zero applied field."""
import argparse
from math import sqrt

import glc


def calculation(order=4, h=1.8):
    cell = glc.unit_cell([1, 0], [.5, sqrt(3)/2], coordinates="fractional")
    cell.add_site([0, 0])
    cell.add_site([1/3, 1/3])
    m = glc.model(cell, spin=.5)
    m.add_exchange(glc.neighbours(cell), [[.9, 0, 0], [0, .9, 0], [0, 0, 1.2]])
    calc = glc.high_field(m, order=order, reference_fields=[[0, 0, h], [0, 0, -h]])
    calc.add_two_particle(momenta=[])
    calc.add_dynamical_structure_factor({"sz": glc.spin([0, 0, 1])})
    return calc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--h", type=float, default=1.8, help="reference energy in meV")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--save")
    args = parser.parse_args()
    result = calculation(args.order, args.h).run(threads=args.threads)
    if args.save:
        result.save(args.save)
    q = [[.5, 0]]
    point, = result.pair_weight_series(q)
    weights = point.total_weight("sz")
    print("Hamiltonian order", result.order, "at reference energy", args.h, "meV")
    print("Integrated Szz pair weight through order", weights.order)
    print(list(weights.coefficients))
    # A small relative-coordinate cutoff and a truncated series illustrate the API.
    grid = [2 + i/4 for i in range(13)]
    point, = result.pair_spectrum(q, at=1, cutoff=max(5, args.order), mesh=24,
                                  frequencies=grid, eta=.1)
    print("Continuum intervals (meV)", point["continuum"])
    print("Bound energies (meV)", [p.energy for p in point.bound_states])
    print("Energy (meV)    Szz pair response per spin (1/meV)")
    for w, intensity in zip(grid, point.spectrum("sz")):
        print(f"{w:8.2f}        {intensity:.9g}")
