"""Reproduce the experimental [111] coupled-spectrum benchmark.

See docs/python/coupled-kitaev.md. Uses only public GLC operations and
in-memory changes of series variable. All field scans use the native coupled solver.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import numpy as np
import glc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/examples"))
from coupled_kitaev_111 import calculation


LABELS = (r"$\Gamma'$", "M", r"$\Gamma$", "K", r"$\mathrm{M}'$")
VERTICES = np.array([[1, 1], [.5, .5], [0, 0], [1/3, -1/3], [.5, -.5]])
TICKS = np.array([0, 1, 2, 2 + 2/np.sqrt(3), 2 + np.sqrt(3)])


def path(steps):
    # Keep the midpoint of Gamma-K, where the paper gives another ED point.
    grid = [np.linspace(a, b, max(2, 2*round((b-a)*steps/2)), endpoint=False)
            for a, b in zip(TICKS, TICKS[1:])]
    d = np.concatenate(grid + [TICKS[-1:]])
    q = np.column_stack([np.interp(d, TICKS, x) for x in VERTICES.T])
    return d, q


def reexpand(result, k, shift):
    """Re-expand the unit exchange series in u=1/(h+shift), only for this test.

    H(u) = (1-shift*u) H_unit(2*K*u/(1-shift*u)). Excitation energies
    and vertices acquire the prefactor. Source columns have no energy units.
    Operate on all blocks with the same linear map, including the lift.
    """
    n = result.order
    inner = glc.Series([0] + [2*k*shift**j for j in range(n)])
    t = np.array([glc.Series(row).compose(inner).coefficients for row in np.eye(n+1)])
    kinetic = t.copy()
    kinetic[:, 1:] -= shift*t[:, :-1]
    data = deepcopy(dict(result))

    def apply(entries, transform):
        if not entries:
            return
        old = np.array([item["coefficients"] for item in entries])
        new = (old.transpose(0, 2, 1) @ transform).transpose(0, 2, 1)
        for entry, values in zip(entries, new):
            entry["coefficients"] = values.tolist()

    apply(data["asymptotic_hopping"], kinetic)
    for name in ("single_block", "conversion", "interaction"):
        apply(data["coupled"][name], kinetic)
    for section in ("dynamics", "coupled"):
        for p in data[section]["probes"]:
            apply(p["transition_amplitudes"], t)
    for entry in data["series"].values():
        entry["coefficients"] = (np.array(entry["coefficients"]) @ kinetic).tolist()
    data["test_change_of_variable"] = {"K": k, "reference_shift": shift}
    return glc.experimental.CoupledResult(data)


def compare(a, b):
    n = min(a.order, b.order)

    def delta(x, y):
        zero = (0,) * (n+1)
        return max((abs(v-w) for key in x.keys() | y.keys()
                    for v, w in zip(x.get(key, zero)[:n+1], y.get(key, zero)[:n+1])), default=0.)

    err = [delta(getattr(a, key), getattr(b, key)) for key in
           ("single_block", "asymptotic_hopping", "conversion", "interaction")]
    for key in ("single_amplitudes", "pair_amplitudes"):
        err += [delta(getattr(a, key)[p], getattr(b, key)[p]) for p in a.probes]
    print("Order", n, "largest difference per kernel / source", err, flush=True)
    if max(err) > 1e-10:
        raise ArithmeticError("reference re-expansion failed")


def scan(result, momenta, h, *, shift, order, cutoff, mesh=32):
    # The normalized reference has unit gap. Put energies and continuum
    # edges in the units of the physical Hamiltonian before broadening.
    scale = h + shift
    points = result.spectrum(momenta, at=1/scale, order=order, cutoff=cutoff, mesh=mesh)
    answer = []
    for p in points:
        response = p["response"]
        energies = [x["energy"] * scale for x in response["groups"]]
        weight = [sum(x["tensor"][a][a][0] for a in range(3)) for x in response["groups"]]
        if min(weight) < -1e-10 or response["sum_rule_residual"] > 1e-9:
            raise ArithmeticError("inconsistent spectral weights")
        answer.append((energies, weight, p["continuum"][0][0] * scale))
    return answer


def generate(result, directory, workers):
    order = result.order
    radius = 7
    distance, q = path(48)
    with ThreadPoolExecutor(workers) as pool:
        for h in (2., 1.5, 1.):
            def block(batch):
                return scan(result, batch.tolist(), h, shift=1, order=order, cutoff=radius)

            points = [point for batch in pool.map(block, np.array_split(q, workers))
                      for point in batch]
            rows = [(x, *p) for x, p in zip(distance, points)]
            (directory/f"fm{h:.1f}-{order}-{radius}.json").write_text(json.dumps(rows))
            print("Computed path at field", h, flush=True)

        def midpoint(h, source=result):
            e, w, edge = scan(source, [[.75, .75]], h, shift=1, order=order, cutoff=radius)[0]
            return dict(h=h, e=e, w=w, lower=edge)

        rows = list(pool.map(midpoint, np.linspace(3, 1, 81)))
        (directory/f"fm-field{order}.json").write_text(json.dumps(rows))
        # Artificial diagnostic. Hold both diagonal blocks and both source
        # columns fixed, changing only the conversion block and its adjoint.
        data = dict(result)
        data["coupled"] = dict(result["coupled"], conversion=[])
        off = glc.experimental.CoupledResult(data)
        control = list(pool.map(lambda h: midpoint(h, off), (3, 2.5, 2, 1.875, 1.75, 1.5, 1.25, 1)))
        (directory/"without-g.json").write_text(json.dumps(control))


def trace(points, omega, sigma):
    """Gaussian convolution of the trace of the GLC pole tensors per spin."""
    image = []
    for energy, weight, _ in points:
        kernel = np.exp(-0.5*((omega[:, None] - energy) / sigma)**2)
        image.append(kernel @ weight / (np.sqrt(2*np.pi) * sigma))
    return np.array(image).T


# 24-site ED markers inside the axes of Fig. 5(c), digitized in PDF units.
# Columns are Gamma' (= Gamma), M (= M'), Gamma-K midpoint and K.
ED = {
    2: ([1.81720, 3.67110], [2.39730, 3.12340],
        [2.09610, 3.54550, 3.98900], [2.69480, 2.78788]),
    1: ([.81566, 1.66004, 2.03214, 2.06549], [1.26370, 1.82040, 2.06827, 2.21525],
        [1.02860, 1.88440, 2.08349, 2.26104], [1.51661, 1.57488, 2.09560]),
}


def colors():
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    cmap = LinearSegmentedColormap.from_list("spin", ["#ffffff", "#d2e8eb", "#64b0b3",
                                                      "#24527a", "#111637"])
    return {"norm": LogNorm(0.005, 1, clip=True), "cmap": cmap}


def energy_map(scans, order, cutoff, sigma, filename):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(scans), 1, figsize=(5.4, 2.15*len(scans)+1.25),
                             sharex=True, sharey=True, squeeze=False, layout="none")
    fig.subplots_adjust(left=.105, right=.96, bottom=.135, top=.854, hspace=.115)
    fig.suptitle(r"Ferromagnetic Kitaev model  $\cdot$  [111] field", y=.985, fontsize=14)
    fig.text(.53, .927, rf"Spin $\frac{{1}}{{2}}$     $K=-1$     Order {order}     $R={cutoff}$     $\sigma={sigma:g}$",
             ha="center", size=10)
    omega = np.linspace(.5, 4.4, 781)
    line = "#8c4594"
    red = "#d32d32"
    for ax, (h, distance, points) in zip(axes[:, 0], scans):
        z = trace(points, omega, sigma)
        image = ax.pcolormesh(distance, omega, z, shading="gouraud", rasterized=True, **colors())
        ax.plot(distance, [p[2] for p in points], "--", color=line, lw=1.05)
        for tick in TICKS[1:-1]:
            ax.axvline(tick, color=".45", lw=.55, ls=":", zorder=1.1)
        if h in ED:
            g, m, mid, k = ED[h]
            for x, energies in zip([*TICKS, np.mean(TICKS[2:4])], (g, m, g, k, m, mid)):
                ax.scatter([x]*len(energies), energies, s=13, fc=red, ec="white", lw=.45,
                           zorder=5, clip_on=False)
        ax.text(.95, .875, rf"$h={h:g}$", ha="right", va="center", transform=ax.transAxes,
                fontsize=12, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set(xlim=(0, TICKS[-1]), ylim=(omega[0], omega[-1]), ylabel=r"Energy $\omega$",
               xticks=TICKS, xticklabels=LABELS, yticks=[1, 2, 3, 4])
        ax.xaxis.set_tick_params(which="minor", bottom=False, top=False)
        ax.tick_params(axis="x", labelsize=12)
    fig.legend(handles=[Line2D([], [], color="#142549", lw=3, label="Spin intensity"),
                        Line2D([], [], color=line, ls="--", lw=1.1, label="Pair threshold"),
                        Line2D([], [], color=red, marker="o", ls="", label="24-site ED")],
               loc="upper center", bbox_to_anchor=(.53, .916), ncol=3, columnspacing=1.45)
    bar = fig.colorbar(image, cax=fig.add_axes([.23, .051, .59, .012]), orientation="horizontal")
    bar.set_ticks([.005, .01, .05, .2, 1], labels=["0.005", "0.01", "0.05", "0.2", "1"])
    bar.ax.tick_params(labelsize=9)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def concentrated(energy, weight, width=.1):
    # Remove the single isolated lowest group. Find the largest fraction
    # of the remaining weight in any interval of the specified full width.
    e, w = np.asarray(energy[1:]), np.asarray(weight[1:])
    sums = np.r_[0., np.cumsum(w)]
    right = np.searchsorted(e, e + width, side="right")
    return np.max(sums[right] - sums[:-1]) / sums[-1]


def field_map(fields, points, order, cutoff, sigma, filename, control):
    import matplotlib.pyplot as plt
    fig, (ax, bottom) = plt.subplots(2, 1, figsize=(5.4, 5.2), sharex=True,
                                    height_ratios=[2.1, 1], layout="none")
    fig.subplots_adjust(left=.15, right=.955, bottom=.112, top=.82, hspace=.09)
    fig.suptitle(r"Halfway from $\Gamma'$ to M", fontsize=14, y=.99)
    fig.text(.55, .898, rf"Order {order}     $R={cutoff}$     $\sigma={sigma:g}$",
             ha="center", size=10)
    offsets = np.linspace(-.22, 2.36, 517)
    relative = [(e-h, w, edge-h) for h, (e, w, edge) in zip(fields, points)]
    z = trace(relative, offsets, sigma)
    ax.pcolormesh(fields, offsets, z, shading="gouraud", **colors())
    ax.plot(fields, [p[2] for p in relative], "--", lw=1.25, color="#8c4594")
    ax.text(2.52, 2.08, "Pair threshold", color="#823886", fontsize=10, ha="right")
    ax.set(ylim=(offsets[0], offsets[-1]), ylabel=r"Energy $\omega-h$")
    bottom.plot(fields, [100*concentrated(e, w) for e, w, _ in points],
                color="#24527a", lw=1.5, marker=".", markersize=3, label="Coupled")
    bottom.plot([p[0] for p in control], [100*concentrated(*p[1:]) for p in control],
                color="#d45326", ls="--", marker="o", ms=3, lw=1.1, label="Conversion off")
    bottom.legend(loc="lower left", bbox_to_anchor=(.01, -.02), ncol=2, columnspacing=.9,
                  handletextpad=.5, fontsize=9)
    bottom.set(xlim=(fields[0], fields[-1]), xlabel=r"Decreasing field $h$", ylim=(0, 104),
               ylabel="Weight (%)", yticks=[0, 25, 50, 75, 100], xticks=[3, 2.5, 2, 1.5, 1])
    bottom.text(.04, .43, "Peak weight in a 0.10 window", fontsize=10,
                transform=bottom.transAxes)
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def render(directory):
    import matplotlib.pyplot as plt

    plt.style.use(ROOT / "scripts/default.mplstyle")
    scans = []
    for h in (2., 1.5, 1.):
        rows = json.loads((directory/f"fm{h:.1f}-8-7.json").read_text())
        distance = np.array([p[0] for p in rows])
        points = [(np.array(e), np.array(w), edge) for _, e, w, edge in rows]
        scans.append((h, distance, points))
    energy_map(scans, 8, 7, .03, directory/"coupled-kitaev.png")
    rows = json.loads((directory/"fm-field8.json").read_text())
    fields = [p["h"] for p in rows]
    points = [(np.array(p["e"]), np.array(p["w"]), p["lower"]) for p in rows]
    control = [(p["h"], p["e"], p["w"]) for p in
               json.loads((directory/"without-g.json").read_text())]
    field_map(fields, points, 8, 7, .03, directory/"coupled-field.png", control)
    with (directory/"field.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["field", "lowest", "pair_edge", "brightest_above_lowest",
                         "fraction_width_0.10", "fraction_conversion_off"])
        off = {h: concentrated(e, w) for h, e, w in control}
        for h, (e, w, edge) in zip(fields, points):
            writer.writerow([h, e[0], edge, e[1+np.argmax(w[1:])],
                             concentrated(e, w), off.get(h, "")])


def checks(unit, directory, workers):
    momenta = [[1, 1], [.5, .5], [1/6, -1/6], [1/3, -1/3], [.75, .75]]
    with (directory/"controls.csv").open("w", newline="") as f, ThreadPoolExecutor(workers) as pool:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["K", "h", "shift", "order", "R", "q1", "q2", "first", "second", "pair_edge",
                    "brightest_above_lowest", "fraction_width_0.10"])
        for k, shift in [(-1, 0), (-1, 1), (-1, 1.5), (-1, 2), (1, 0)]:
            r = reexpand(unit, k, shift)
            fields = (2, 1.5, 1) if k < 0 else (3, 4)
            orders = (5, 6, 7, 8) if shift == 1 else (6, 8)
            jobs = [(h, n, 6 if k < 0 else 5, momenta) for h in fields for n in orders]
            if shift == 1:
                jobs.extend((h, 8, radius, momenta[-1:]) for h in fields for radius in (5, 7, 9))

            def solve(job):
                h, n, radius, q = job
                return scan(r, q, h, shift=shift, order=n, cutoff=radius)

            for (h, n, radius, q), points in zip(jobs, pool.map(solve, jobs)):
                for xy, (e, weight, edge) in zip(q, points):
                    w.writerow([k, h, shift, n, radius, *xy, e[0], e[1], edge,
                                e[1+np.argmax(weight[1:])], concentrated(e, weight)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--unit", type=Path, help="reuse a saved order-eight unit-exchange result")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--checks", action="store_true", help="additional reference and radius scans")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        if args.unit:
            unit = glc.experimental.CoupledResult.load(args.unit)
            expected = glc.native_input(calculation(8, k=.5, shift=0).request())
            if (unit.order != 8 or "reference_fields" in unit["input"]["expansion"] or
                    any(unit["input"][key] != expected[key] for key in ("model", "dynamics"))):
                raise ValueError("expected eighth-order unit-exchange Cartesian sources")
        else:
            unit = glc.experimental.coupled(calculation(8, k=.5, shift=0), threads=args.threads)
            unit.save(directory/"unit.json")
        r = reexpand(unit, -1, 1)
        # Compare to direct, independent use of GLC's reference_fields.
        direct = glc.experimental.coupled(calculation(6), threads=args.threads)
        compare(r, direct)
        if args.checks:
            checks(unit, directory, min(args.threads, 8))
        generate(r, directory, min(args.threads, 16))
    render(directory)


if __name__ == "__main__":
    main()
