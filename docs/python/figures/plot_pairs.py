"""Reproduce the XXZ figure from the saved result in docs/python/pairs.md.

With GLC and Matplotlib installed, run from the repository root.

    python docs/python/figures/plot_pairs.py xxz-pairs.json
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import glc


def spectrum(result):
    """Evaluate the total intensity and sum the scattering groups separately."""
    omega = [4.3 + i / 100 for i in range(311)]
    eta = .08
    point, = result.pair_spectrum([[0]], at=1, order=4, cutoff=128, mesh=128,
                                  frequencies=omega, eta=eta)
    response = point["response"]
    bound, = [c for c in point["candidates"] if c["status"] == "bound"]
    levels = [g for g in response["groups"]
              if not g["first"] <= bound["box_index"] < g["first"] + g["multiplicity"]]
    total = [w[0][0][0] for w in response["structure_factor"]]
    scattering = [sum(g["tensor"][0][0][0] * eta / math.pi /
                      ((w - g["energy"])**2 + eta**2) for g in levels)
                  for w in omega]
    return omega, total, scattering


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path, default=Path("xxz-pairs.png"))
    args = parser.parse_args()
    result = glc.Result.load(args.result)
    if result.order != 4 or [p["name"] for p in result["two_particle"]["probes"]] != ["D"]:
        parser.error("Expected the fourth-order D response from the XXZ pair tutorial.")
    q = [i / 128 for i in range(65)]
    path = result.pair_spectrum([[k] for k in q], cutoff=48, mesh=64)
    lower, upper = zip(*(p["continuum"][0] for p in path))
    energies = []
    for point in path:
        pole, = [c for c in point["candidates"] if c["status"] == "bound"]
        energies.append(pole["energy"])
    omega, total, scattering = spectrum(result)

    plt.style.use(Path(__file__).resolve().parents[3] / "scripts/default.mplstyle")
    fig, (disp, spec) = plt.subplots(1, 2, figsize=(6.7, 3.9), sharey=True,
                                    gridspec_kw={"width_ratios": [1.3, 1]})
    disp.fill_between(q, lower, upper, color="C2", alpha=.18, linewidth=0)
    disp.plot(q, lower, q, upper, color="C2", lw=1)
    disp.plot(q, energies, color="C0", lw=1.8)
    disp.text(.18, 6, "Scattering states", color="#174776", ha="center", va="center")
    disp.text(.24, 4.55, "Bound state", color="#b21824", ha="center")
    disp.set(xlim=(0, .5), ylim=(4.3, 7.4), ylabel=r"Excitation energy $\omega$",
             xlabel=r"Total momentum $q$ (r.l.u.)", title="Two reversed spins")
    spec.axhspan(lower[0], upper[0], color="C2", alpha=.10, linewidth=0)
    spec.semilogx(total, omega, color="#242127", lw=1.5, label="Total")
    spec.semilogx(scattering, omega, "--", color="C2", lw=1.6, label="Continuum")
    spec.set(xlim=(.0001, 1.5), xlabel=r"$S_D(q,\omega)$ per spin", title=r"Bond response at $q=0$")
    spec.legend(loc="upper right", handlelength=1.6)
    for ax in (disp, spec):
        ax.tick_params(which="both", direction="in")
    fig.savefig(args.output, dpi=220)


if __name__ == "__main__":
    main()
