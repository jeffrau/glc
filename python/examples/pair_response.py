"""Exclusive two-particle Sxx in the transverse-field Ising chain."""
import argparse
from pathlib import Path

import glc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if not 0 <= args.order <= 12:
        parser.error("choose an order from 0 to 12")
    cfg = glc.load_example("tfim_chain")
    cfg["expansion"].update(two_particle=True, order=args.order, evaluate_at=.5,
                            momenta=[[0], [.25], [.5]])
    cfg["limits"] = {"max_states": 2**(args.order+1)}
    cfg["dynamics"] = {"probes": [dict(cfg["observable"], name="Sx")]}
    result = glc.run(cfg, threads=1)
    if args.save:
        result.save(args.save)

    print("Order", result.order)
    print("Integrated weight series at K=0", result.series("two_particle_weight_q0_probe0").coefficients)
    grid = [2 + i/4 for i in range(17)]
    point = result.pair_spectrum([[0]], at=.5, cutoff=128, frequencies=grid, eta=.12)[0]
    response = point["response"]
    print("Spectral sum residual", response["sum_rule_residual"])
    print("omega    Sxx(K=0, omega)")
    for w, tensor in zip(grid, response["structure_factor"]):
        print(f"{w:5.2f}    {tensor[0][0][0]:.9f}")


if __name__ == "__main__":
    main()
