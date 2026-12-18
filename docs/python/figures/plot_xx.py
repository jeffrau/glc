"""Plot the high-temperature XX example from the Python extrapolation guide."""

import argparse
import math
from pathlib import Path

import glc
import matplotlib.pyplot as plt


def exact_heat(beta, points=2048):
    step = 2 * math.pi / points
    arguments = (beta * math.cos(step*j) / 2 for j in range(points))
    return math.fsum((x / math.cosh(x))**2 for x in arguments) / points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="xx-thermal.json from the tutorial")
    parser.add_argument("--output", type=Path, default=Path("xx-continuation.png"))
    args = parser.parse_args()
    heat = glc.Result.load(args.result).heat_capacity()
    if heat.order != 12 or heat.coefficients[:5] != (0, 0, .125, 0, -3/128):
        parser.error("Expected the twelfth-order heat capacity from the XX tutorial.")

    p66 = heat.pade(6, 6)
    p64 = heat.pade(6, 4)
    ida = heat.differential_approximant(4, 3, 3)
    pole = p66.select_pole(positive=True).position.real
    beta = [i / 100 for i in range(601)]
    reference = [exact_heat(b) for b in beta]
    plt.style.use(Path(__file__).resolve().parents[3] / "scripts/default.mplstyle")
    fig, (curve, error) = plt.subplots(1, 2, figsize=(7, 3.45))
    curve.plot(beta, reference, color=".12", lw=1.8, label="Exact")
    curve.plot(beta, heat(beta), color="C0", ls="--", label="Taylor, order 12")
    # Separate the segments on opposite sides of the real pole.
    for sign, label in ((-1, "Padé [6/6]"), (1, None)):
        x = [b for b in beta if sign * (b - pole) > 0]
        curve.plot(x, [p66.evaluate(b) for b in x], color="C2", label=label, lw=1.25)
    curve.axvline(pole, color="C2", lw=.85, ls=":")
    curve.set(xlim=(0, 6), ylim=(0, .45), ylabel=r"$C/(N_s k_B)$", title="XX chain")
    curve.legend(loc="upper left", fontsize=9, handlelength=1.8)
    for fit, label, color in ((p64, "Padé [6/4]", "C1"), (ida, "IDA (4, 3, 3)", "C2")):
        delta = [abs(fit.evaluate(b) - c) for b, c in zip(beta[150:], reference[150:])]
        error.semilogy(beta[150:], delta, color=color, label=label)
        error.plot(4, delta[250], "o", color=color)
    error.set(xlim=(1.5, 6), ylim=(3e-9, 1e-2), ylabel="Absolute error",
              title="Two continuations")
    error.axvline(4, color=".45", lw=.8, ls=":", zorder=0)
    error.legend(loc="lower right", fontsize=9)
    for ax in (curve, error):
        ax.set_xlabel(r"Inverse temperature $\beta J$")
        ax.tick_params(which="both", direction="in")
    fig.savefig(args.output, dpi=220)


if __name__ == "__main__":
    main()
