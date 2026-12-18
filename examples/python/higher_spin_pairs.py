"""High-field spin-S pair series with general exchange and optional local probe."""
from fractions import Fraction
import argparse
from pathlib import Path
import time

import glc


def configuration(*, spin=2, order=6, probe=False):
    if not 1 <= spin <= 50 or (2 * spin) % 1:
        raise ValueError("this example needs an integer or half-integer spin from 1 to 50")
    cfg = {
        "model": {
            "name": "Anisotropic spin-S chain",
            "dimension": 1, "field": [0, 0, 2], "sites": [{"spin": spin}],
            "bonds": [{"a": 0, "b": 0, "delta": [1],
                       "J": [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]]}],
        },
        "expansion": {"kind": "high_field", "two_particle": True, "order": order, "momenta": []},
        "limits": {"max_states": 400000},
    }
    if probe:
        # The local operator connects the fully polarized state to its
        # normalized double. The basis is ordered by decreasing S^z.
        size = int(2 * spin) + 1
        q = [[0.] * size for _ in range(size)]
        q[0][2] = q[2][0] = 1.
        cfg["dynamics"] = {"probes": [{"kind": "onsite", "name": "Q", "matrices": [q]}]}
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spin", type=Fraction, default=2, help="physical spin, e.g. 3/2")
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--full", action="store_true", help="exhaustive small-cluster check")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    try:
        cfg = configuration(spin=args.spin, order=args.order, probe=args.probe)
    except ValueError as exc:
        parser.error(str(exc))
    cfg["limits"]["compact_states"] = not args.full
    start = time.perf_counter()
    result = glc.run(cfg)
    print(f"S = {args.spin}, order {result.order}, {time.perf_counter()-start:.3f} s")
    print("Largest state count", result["largest_cluster_states"])
    if args.save:
        result.save(args.save)
    for point in result.pair_bound_series([[0], [.25], [.5]], mesh=128):
        print("q", point["q"], point["status"])
        for shell in point["shells"]:
            for pole in shell["poles"]:
                print(pole["status"], pole["energy"])
                if args.probe:
                    print("Residue", [t[0][0][0] for t in pole["tensor"]])


if __name__ == "__main__":
    main()
