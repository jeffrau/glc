"""Spin-1/2 Kitaev honeycomb in a [111] field. Pair weight for Sz."""
import argparse
from pathlib import Path

import glc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    cfg = glc.load_example("kitaev_111")
    cfg["expansion"].update(two_particle=True, order=args.order, evaluate_at=.2)
    cfg["symmetry"]["enabled"] = False
    cfg["dynamics"] = {"probes": [
        dict(kind="spin", name="Sz", direction=[0, 0, 1]),
        dict(kind="spin", name="Sz_A", direction=[0, 0, 1], weights=[1, 0]),
    ]}
    cfg["observable"] = cfg["dynamics"]["probes"][1]
    result = glc.run(cfg, threads=args.threads)
    pair = result["two_particle"]
    print("Pair workers", pair["workers"], "finite solves", pair["kernel_batching"]["evaluated_kernels"])
    if args.save:
        result.save(args.save)
    print("Integrated pair-weight series for Sz per spin, order", result.order)
    for i, name in enumerate(("Gamma", "M", "K")):
        print(name, result.series(f"two_particle_weight_q{i}_probe0").coefficients)


if __name__ == "__main__":
    main()
