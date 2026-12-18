"""One excitation coupled to an adjacent pair on a chain. See docs/python/experimental.md."""

import argparse
from pathlib import Path

import glc


def chain(order, g=0.05):
    """H0 counts excitations. Hopping is 0.2 and each conversion vertex is g/2."""
    m = glc.model()
    n = [[0, 0], [0, 1]]
    x = [[0, 1], [1, 0]]
    up = [[0, 1], [0, 0]]
    down = [[0, 0], [1, 0]]
    a = m.add_local(n, {"n": n, "x": x, "up": up, "down": down}, physical_spins=1)
    bond = m.cell.bond(a, a, [1])
    m.add_product(bond, "up", "down", 0.2)
    m.add_product(bond, "down", "up", 0.2)
    m.add_product(bond, "n", "x", g / 2)
    m.add_product(bond, "x", "n", g / 2)

    calc = glc.local_product(m, order=order)
    calc.add_dynamical_structure_factor({"x": glc.operator(a, "x"),
                                         "pair": glc.product(bond, "x", "x")})
    return calc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4 if glc.has_openmp else 1)
    parser.add_argument("--cutoff", type=int, default=128)
    parser.add_argument("--eta", type=float, default=0.02)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = glc.experimental.coupled(chain(args.order), threads=args.threads)
    if args.save:
        result.save(args.save)
    pair = (0, 0, (1, 0, 0))
    print("Adjacent conversion coefficients", result.conversion.get((pair, 0, (0, 0, 0))))
    omega = [1.3 + i / 2000 for i in range(401)]
    point, = result.spectrum([[0]], cutoff=args.cutoff, frequencies=omega, eta=args.eta)
    response = point["response"]
    intensity = [a[0][0][0] for a in response["structure_factor"]]
    print("Order", result.order, "at q=0, radius", point["cutoff"], "eta", args.eta)
    print("Pair continuum estimate", point["continuum"])
    print("Peak grid energy", omega[intensity.index(max(intensity))])
    print("Sum rule residual", response["sum_rule_residual"])
    if args.plot:
        import math
        import matplotlib.pyplot as plt
        style = Path(__file__).resolve().parents[2] / "scripts" / "default.mplstyle"
        if style.exists():
            plt.style.use(style)
        fig, ax = plt.subplots(figsize=(4.8, 3.45))
        # With g=0 this source excites one exact pole at 1+2t.
        free = [args.eta / (math.pi * ((w - 1.4)**2 + args.eta**2)) for w in omega]
        ax.plot(omega, free, "--", color="0.4", label=r"$g=0$")
        ax.plot(omega, intensity, label=r"$g=0.05$")
        ax.set(xlabel=r"Energy $\omega$", ylabel=r"$S^{xx}(0,\omega)$",
               title=rf"Order {result.order}, $q=0$, $R={args.cutoff}$, $\eta={args.eta:g}$",
               xlim=(1.34, 1.46), ylim=(0, None))
        ax.legend()
        fig.savefig(args.plot, dpi=220)


if __name__ == "__main__":
    main()
