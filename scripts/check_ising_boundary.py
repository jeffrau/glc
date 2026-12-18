"""Check the Ising exterior optimization against both independent controls."""
import argparse
import copy
import json
from pathlib import Path
import random
from statistics import median
import sys

import glc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_probe_support import run
from check_spin_graphs import compare


def model(dim, order, kind="tilted", spin=1, threads=16):
    exchange = [[-.32, 0, 0], [0, -.32, 0], [0, 0, -.56]]
    field = [0, 0, 5.]
    if kind != "conserving":
        exchange[1][1] = -.19
    if kind == "tilted":
        field[:2] = [.19, -.23]
        exchange[0][1], exchange[2][0], exchange[1][2] = -.09, .13, .07
    axes = [[0, 0, 1]]
    bonds = [dict(a=0, b=0, delta=[int(i == j) for i in range(dim)], J=copy.deepcopy(exchange))
             for j in range(dim)]
    return dict(model=dict(dimension=dim, field=field, sites=[dict(twice_spin=spin)], bonds=bonds),
                expansion=dict(kind="ising", reference_axes=axes, order=order, two_particle=True,
                               momenta=[[.14, .21, .13][:dim]]),
                limits=dict(max_states=16384, threads=threads))


def mixed(seed, order=1):
    """A repeated A-B pair, plus inequivalent links and a longer bond."""
    rng = random.Random(seed)
    c = model(2, order, threads=2 if glc.has_openmp else 1)
    c["model"]["sites"] = [dict(twice_spin=1+seed % 3),
                           dict(twice_spin=1+(seed+1) % 3, position=[.5, .25])]
    c["expansion"]["reference_axes"] = [[.28, 0, .96], [0, -.6, .8]]
    c["model"]["field"] = [.21, -.13, 7.]
    j = [[rng.uniform(-.22, .22) for _ in range(3)] for _ in range(3)]
    jt = [list(row) for row in zip(*j)]
    k = copy.deepcopy(j)
    k[2][2] += .017
    c["model"]["bonds"] = [
        dict(a=0, b=1, delta=[0, 0], J=j),
        dict(a=1, b=0, delta=[1, 0], J=jt),
        dict(a=0, b=1, delta=[0, 1], J=j),
        dict(a=1, b=0, delta=[0, 1], J=jt),
        dict(a=0, b=1, delta=[1, -1], J=k),
        dict(a=0, b=0, delta=[2, 0], J=k)]
    c["dynamics"] = dict(probes=[dict(kind="spin", direction=[0, 1, 0]),
                                dict(kind="bond", tensor=j, bond_indices=[0, 2])])
    c["observable"] = dict(kind="spin", direction=[1, 0, 0])
    c["limits"]["reuse_response"] = bool(seed % 2)
    return c


def check(cfg, exhaustive=True):
    fast = glc.run(cfg)
    t = fast["two_particle"]
    s = t["ising_support"]
    one, two = t["one_frozen_solves"], t["two_frozen_solves"]
    assert one+two == s["compact_frozen_solves"]+s["full_frozen_solves"]
    assert s["frozen_cache_bytes"] <= cfg["limits"].get("kernel_cache_bytes", 64 << 20)
    control = copy.deepcopy(cfg)
    control["limits"].update(ising_boundary_reuse=False, threads=1)
    old = glc.run(control)
    if not s["closed_boundaries"]:
        assert old["two_particle"]["one_frozen_solves"] == one+s["one_frozen_hits"]
        assert old["two_particle"]["two_frozen_solves"] == two+s["two_frozen_hits"]
    n, error = compare(fast.to_dict(), old.to_dict())
    report = dict(values=n, error=error, one_hits=s["one_frozen_hits"],
                  two_hits=s["two_frozen_hits"], solves=one+two)
    if exhaustive:
        control["limits"].update(compact_states=False, excitation_graphs=False,
                                 reuse_response=False)
        full = glc.run(control)
        n, error = compare(fast.to_dict(), full.to_dict())
        report.update(full_values=n, full_error=error)
    return report


def conserving_bands():
    """Independent single-particle bands on a bipartite spin-one, spin-3/2 lattice."""
    import cmath
    import math
    edges = [([0, 0], -.21, .07, -.32), ([1, 0], -.25, -.03, -.22),
             ([0, 1], -.17, .05, -.25)]
    bonds = [dict(a=0, b=1, delta=r, J=[[j, d, 0], [-d, j, 0], [0, 0, k]])
             for r, j, d, k in edges]
    cfg = dict(model=dict(dimension=2, field=[0, 0, 4], bonds=bonds,
                          sites=[dict(twice_spin=2), dict(twice_spin=3, position=[.3, .4])]),
               expansion=dict(kind="ising", reference_axes=[[0, 0, 1]]*2, two_particle=True,
                              order=2, momenta=[]), limits=dict(max_states=1024))
    result = glc.run(cfg)
    p = result["two_particle"]
    assert p["ising_support"]["closed_boundaries"] == p["cluster_count"] > 0
    assert p["one_frozen_solves"] == p["two_frozen_solves"] == 0
    k = sum(e[3] for e in edges)
    a, b = 4-1.5*k, 4-k
    points = [[i/9, j/9] for i in range(9) for j in range(9)]
    errors = []
    for (x, y), band in zip(points, result.spectrum(points, at=1.), strict=True):
        t = math.sqrt(1.5)*sum(complex(j, -d)*cmath.exp(2j*math.pi*(x*u+y*v))
                               for (u, v), j, d, _ in edges)
        split = math.hypot((a-b)/2, abs(t))
        for sign, value in zip((-1, 1), band["energies"], strict=True):
            errors.append(abs(value-((a+b)/2+sign*split)))
    assert max(errors) < 1e-12, max(errors)
    return dict(input=cfg, mesh=9, coupling=1., energies=len(errors), max_error=max(errors))


def record(result, row):
    t = result["two_particle"]
    row.update(clusters=t["cluster_count"], one=t["one_frozen_solves"],
               two=t["two_frozen_solves"], ising=t["ising_support"])
    for name in ("ising_frozen_boundary", "ising_pair_boundary_and_subtraction", "pair_kernels"):
        row[name] = result["phase_seconds"].get(name)
    return row


def measure(args, label, cfg, repeats):
    data = dict(label=label, input=cfg, before=[], after=[], error=0.)
    old = copy.deepcopy(cfg)
    if not args.baseline:
        old["limits"]["ising_boundary_reuse"] = False
    for n in range(repeats):
        results = {}
        for mode in (("before", "after") if n % 2 == 0 else ("after", "before")):
            binary = (args.baseline or args.binary) if mode == "before" else args.binary
            source = old if mode == "before" else cfg
            result, row = run(binary, source)
            data[mode].append(record(result, row))
            results[mode] = result
        count, error = compare(results["before"], results["after"])
        data["values"] = count
        data["error"] = max(error, data["error"])
    data["speedup"] = median(r["seconds"] for r in data["before"])/median(
        r["seconds"] for r in data["after"])
    print(label, data["speedup"], data["values"], data["error"], flush=True)
    return data


def plot(data, path):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.style.use(ROOT / "scripts/default.mplstyle")
    fig, ax = plt.subplots(figsize=(6.5, 3.55))
    rows = data["cases"]
    y = np.arange(len(rows))
    before, after = ([median(r["seconds"] for r in item[mode]) for item in rows]
                     for mode in ("before", "after"))
    ax.hlines(y, after, before, color=".58", lw=1.6)
    ax.plot(before, y, "s", color="#984ea3", ms=6, mfc="white", mew=1.4, label="Previous")
    ax.plot(after, y, "o", color="#377eb8", ms=5, label="Reuse")
    for i, item in enumerate(rows):
        ax.text(1.02, i, f"{item['speedup']:.1f}"+r"$\times$", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=11)
    labels = [r["label"].rsplit(",", 1)[0]+r", $N="+str(r["input"]["expansion"]["order"])+"$"
              for r in rows]
    ax.set(yticks=y, yticklabels=labels, xscale="log", ylim=(len(rows)-.45, -.5),
           xlabel="Solver wall time (s)", xlim=(.002, 350))
    ax.set_title("Ising pair expansion with frozen neighbours", loc="left")
    ax.legend(loc="upper right")
    ax.grid(True, axis="x", alpha=.22)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/on/glc")
    parser.add_argument("--baseline", type=Path, help="Pre-change CLI, otherwise disable reuse")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fourth", action="store_true", help="Include a longer fourth-order run")
    parser.add_argument("--stress", action="store_true",
                        help="Repeat three mixed cells to second order including full probe controls")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/validation/ising-boundary")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    data = dict(cpu=next(line.split(":", 1)[1].strip() for line in
                         Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
                threads=args.threads, baseline="separate CLI" if args.baseline else
                "ising_boundary_reuse=false", cases=[], validation={})
    for label, params in (("Chain, tilted, 4", (1, 4)),
                          ("Square, conserving, 3", (2, 3, "conserving")),
                          ("Square, parity, 3", (2, 3, "parity")),
                          ("Cubic, tilted, 2", (3, 2)),
                          ("Square, tilted, 3", (2, 3))):
        c = model(*params, threads=args.threads)
        data["cases"].append(measure(args, label, c, args.repeat))
    if args.fourth:
        data["cases"].append(measure(args, "Square, tilted, 4", model(2, 4, threads=args.threads), 1))
    for i in range(12):
        data["validation"][f"mixed_{i}"] = check(mixed(i))
    for kind in ("conserving", "parity", "tilted"):
        for spin in (1, 2):
            data["validation"][f"{kind}_{spin}"] = check(model(2, 2, kind, spin, threads=1))
    data["bands"] = conserving_bands()

    def save():
        args.output.with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")

    save()
    plot(data, args.output)
    if args.stress:
        data["stress"] = {}
        for i in range(3):
            data["stress"][str(i)] = check(mixed(i, 2))
            save()


if __name__ == "__main__":
    main()
