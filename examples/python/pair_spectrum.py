"""XXZ chain in a field. Compute bound pairs and continuum edges."""
from fractions import Fraction
import argparse
from pathlib import Path

import glc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--cutoff", type=int, default=48)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    cfg = {
        "model": {
            "name": "Ferromagnetic XXZ chain",
            "dimension": 1,
            "field": [0, 0, 2],
            "sites": [{"spin": Fraction(1, 2)}],
            "bonds": [{"a": 0, "b": 0, "delta": [1],
                       "J": [[-.5, 0, 0], [0, -.5, 0], [0, 0, -1]]}],
        },
        "expansion": {"kind": "high_field", "two_particle": True, "momenta": []},
    }
    result = glc.run(cfg, order=args.order)
    if args.save:
        result.save(args.save)
    print("Order", result.order)
    print("K/(2*pi)    lower edge    upper edge    bound energy")
    for p in result.pair_spectrum([[i/16] for i in range(9)], at=1, cutoff=args.cutoff):
        low, high = p["continuum"][0]
        poles = [c["energy"] for c in p["candidates"] if c["status"] == "bound"]
        energy = f"{poles[0]:.8f}" if poles else "unresolved"
        print(f"{p['q'][0]:.4f}      {low:.8f}    {high:.8f}    {energy}")


if __name__ == "__main__":
    main()
