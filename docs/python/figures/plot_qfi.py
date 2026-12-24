"""Draw the staggered QFI figures using the saved result and published points."""
import csv

import glc
import matplotlib.pyplot as plt


def save(fig, filename):
    for ax in fig.axes:
        ax.tick_params(which="both", direction="in")
        ax.legend(loc="upper right", fontsize=9, handlelength=1.8)
    fig.savefig(filename, dpi=220)
    plt.close(fig)


def main():
    r = glc.Result.load("thermal-qfi.json")
    f = r.qfi("z", momentum=[0.5])
    if f.order != 16 or f.coefficients[:4] != (0, 0, .5, .125):
        raise ValueError("Expected the order-16 staggered QFI from the Heisenberg chain.")
    # Menon et al., Fig. 2 (MPS) and Laurell et al., Fig. 7(f) (DMRG and neutrons).
    with open("docs/python/data/thermal-qfi.csv", newline="") as source:
        data = list(csv.DictReader(source))

    # Screen each fit on cooling. A missing value breaks the plotted line.
    reduced = f.shifted(-2)
    t = [i/1000 for i in range(250, 811)]
    curves = {(6, 6): [], (6, 7): [], (7, 6): [], (6, 8): [], (8, 6): []}
    for u in t:
        table = reduced.pade_table(at=1/u, max_degree=8)
        for row in table["approximants"]:
            key = row["m"], row["n"]
            if key in curves:
                curves[key].append(row["value"] / u**2 if row.get("eligible") else None)

    plt.style.use("scripts/default.mplstyle")
    temperature = r"Temperature $k_{\rm B}T/J$"
    qfi = r"$F_Q(\pi)/N_s$"
    fig, (chain, experiment) = plt.subplots(1, 2, figsize=(7, 3.45))
    kelvin = [u * 33.5/.08617333262 for u in t]
    for ax, grid in ((chain, t), (experiment, kelvin)):
        ax.axhline(1, color=".4", ls=":", lw=1)
        ax.plot(grid, curves[6, 8], color="C2", label="GLC [6/8]")
        ax.plot(grid, curves[8, 6], "--", color="C0", label="GLC [8/6]")

    mps = [v for v in data if v["source"] == "MPS"]
    chain.plot([1/float(v["beta_J"]) for v in mps], [float(v["qfi_per_spin"]) for v in mps],
               "o", mec=".12", mfc="white", ms=5, label="MPS")
    chain.set(title="Heisenberg chain", xlabel=temperature, ylabel=qfi,
              xlim=(.23, .8), ylim=(.4, 2.1))

    for name, label, color, marker in (("DMRG", "DMRG", "C1", "s"),
                                       ("KCuF3", r"KCuF$_3$", ".12", "o")):
        rows = [v for v in data if v["source"] == name]
        experiment.errorbar([float(v["temperature_K"]) for v in rows],
                            [float(v["qfi_per_spin"]) for v in rows],
                            yerr=[float(v["half_bar"]) for v in rows],
                            fmt=marker, color=color, mfc="white", lw=1, label=label)
    experiment.set(title=r"KCuF$_3$ and the chain", xlabel="Temperature (K)",
                   ylabel="Normalized QFI", xlim=(-10, 315), ylim=(0, 4.15))
    save(fig, "thermal-qfi.png")

    fig, (raw, pade) = plt.subplots(1, 2, figsize=(7, 3.45))
    warm = [i/1000 for i in range(650, 1251)]
    for n, color in zip((10, 12, 14, 16), ("C0", "C1", "C2", ".12")):
        raw.plot(warm, f.truncate(n)([1/u for u in warm]), color=color, label=f"$N={n}$")
    raw.set(title="Taylor series", xlabel=temperature, ylabel=qfi,
            xlim=(.65, 1.25), ylim=(.25, 1.2))

    pade.axhline(2, xmax=.56, color=".4", ls=":", lw=1)
    for degrees, color, style in [((6, 6), ".12", "-"), ((6, 7), "C1", "-"),
                                  ((7, 6), "C1", "--"), ((6, 8), "C2", "-"),
                                  ((8, 6), "C0", "--")]:
        L, M = degrees
        pade.plot(t, curves[degrees], color=color, ls=style, label=f"$N={L+M+2}$  [{L}/{M}]")
    pade.set(title="Padé approximants", xlabel=temperature, ylabel=qfi,
             xlim=(.25, .65), ylim=(.65, 2.35))
    pade.set_xticks([.25, .35, .45, .55, .65])
    save(fig, "thermal-qfi-orders.png")


if __name__ == "__main__":
    main()
