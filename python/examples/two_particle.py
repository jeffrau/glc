"""Irreducible two-spin interaction in the transverse-field Ising chain."""
import argparse
from pathlib import Path

import glc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--max-states", type=int, help="override the engine state limit")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.max_states is not None and args.max_states < 2:
        parser.error("--max-states must be at least 2")

    cfg = glc.load_example("tfim_chain")
    cfg["expansion"].update(two_particle=True, momenta=[])
    if args.max_states is not None:
        cfg.setdefault("limits", {})["max_states"] = args.max_states
    result = glc.run(cfg, order=args.order, threads=1)

    # A spin hops across its neighbor from {1,2} to {0,1}.
    pair = (0, 0, (1, 0, 0))
    key = pair, pair, (1, 0, 0)
    v = result.two_particle.interaction.get(key, (0j,) * (result.order + 1))
    print("Neighboring pair transfer through order", result.order)
    for n, coefficient in enumerate(v):
        print(n, coefficient)
    if args.save:
        result.save(args.save)


if __name__ == "__main__":
    main()
