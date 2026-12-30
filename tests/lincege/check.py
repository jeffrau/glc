"""Optional NLCE cross-check against a newly generated Lincege catalogue."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import glc


HERE = Path(__file__).resolve().parent
# Highest orders for the quick and extended checks. Each run checks every prefix.
ORDERS = {
    "square": (8, 10),
    "square-coloured": (5, 8),
    "triangular": (6, 8),
    "honeycomb": (6, 10),
    "kagome": (6, 9),
    "square-bonds": (6, 8),
    "kagome-triangles": (6, 8),
    "cubic": (5, 7),
}
BETAS = (0.45, 1.7, 3.0)
FIELD = [0, 0, 0.37]  # At zero field all Ising trees of a given size have the same energy.


def zz(j):
    return [[0, 0, 0], [0, 0, 0], [0, 0, j]]


def expansion(name, links):
    if name == "square-bonds":
        return glc.bonds()
    if name == "kagome-triangles":
        return glc.simplices(3, bonds=links)
    return glc.sites()


def periodic(name):
    axes = [[1, 0], [0, 1]]
    basis = [[0, 0]]
    if name == "cubic":
        axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        basis = [[0, 0, 0]]
    elif name in ("triangular", "honeycomb", "kagome", "kagome-triangles"):
        axes[1] = [0.5, math.sqrt(0.75)]
        if name == "honeycomb":
            basis.append([1/3, 1/3])
        if name.startswith("kagome"):
            basis.extend([[0.5, 0], [0, 0.5]])
    cell = glc.unit_cell(*axes, coordinates="fractional")
    sites = [cell.add_site(r) for r in basis]
    model = glc.model(cell, spin=0.5, field=FIELD)
    nn = glc.neighbours(cell)
    if name == "square-coloured":
        model.add_exchange(sites[0], sites[0], [1, 0], zz(1))
        model.add_exchange(sites[0], sites[0], [0, 1], zz(-0.63))
    else:
        model.add_exchange(nn, zz(1))
    return model, expansion(name, nn), len(sites)


def isolated(name, graph, children, orders):
    # One open graph in a single cell, with no intercell couplings.
    model = glc.model(field=FIELD)
    sites = {i: model.add_spin(0.5) for i in range(1, graph["n_sites"] + 1)}
    links = []
    for i, j, colour in graph["bonds"]:
        links.append(model.add_exchange(sites[i], sites[j], [0], zz({1: 1, 2: -0.63}[colour])))

    # Regenerate each parent's connected subclusters. Matching only totals
    # on the infinite lattice could hide a transfer between two parents.
    parent = graph["cluster_id"]
    label = f"{name} graph {parent}"
    if len(sites) > 1:
        plan = glc.nlce(model, expansion=expansion(name, links), order=orders[parent],
                        symmetry=False, betas=BETAS).plan(threads=1)
        counts = Counter(orders[c] for c in children)
        distinct = Counter(orders[c] for c in set(children))
        equal(label + " full graph", plan.orders[-1]["translated"], 1)
        equal(label + " embeddings", {r["order"]: r["translated"] for r in plan.orders[:-1]},
              dict(counts))
        equal(label + " classes", {r["order"]: r["solves"] for r in plan.orders[:-1]},
              dict(distinct))
    else:
        equal(label + " children", children, [])

    # Use the whole graph as a single unit to obtain its extensive energy
    # without any of the subtractions under test.
    calc = glc.nlce(model, order=1, betas=BETAS, expansion=glc.cells(), symmetry=False)
    return calc.run(threads=1).energy_per_cell.at_order(1)


def equal(label, actual, expected):
    if actual != expected:
        raise AssertionError(f"{label}: got {actual}, expected {expected}")


def check(name, order, data):
    model, scheme, basis = periodic(name)
    first = 0 if name in ("square-bonds", "kagome-triangles") else 1
    grades = list(range(first, order + 1))
    graphs = sorted(data["graphs"], key=lambda g: g["cluster_id"])
    children = data["children"]
    equal(name + " class IDs", [g["cluster_id"] for g in graphs], list(range(1, len(children) + 1)))
    # Lincege numbers columns from one, including the bare spin in a unit
    # expansion. The first nonzero coefficient is the embedding multiplicity.
    columns = [g["n_sites"] if first else g["nlce_order"] for g in graphs]
    equal(name + " columns", set(columns), set(range(1, len(grades) + 1)))
    orders = {i: grades[col - 1] for i, col in enumerate(columns, start=1)}
    weights = []
    for graph, column in zip(graphs, columns, strict=True):
        row = [w * basis for w in graph["weights"]]
        equal(name + " weight length", len(row), len(grades))
        if any(abs(w - round(w)) > 1e-8 for w in row):
            raise AssertionError(f"{name}: nonintegral per-cell weights {row}")
        row = [round(w) for w in row]
        if any(row[:column - 1]) or row[column - 1] <= 0:
            raise AssertionError(f"{name}: wrong first weight at column {column}: {row}")
        weights.append(row)

    # Count every translation before point-group reduction. With graph reuse
    # enabled, GLC also records the compressed number of distinct child terms.
    args = dict(order=order, expansion=scheme, betas=BETAS)
    plan = glc.nlce(model, symmetry=False, **args).plan(threads=1)
    equal(name + " orders", [r["order"] for r in plan.orders], grades)
    equal(name + " translations", [r["translated"] for r in plan.orders if r["order"]],
          data["translated"])
    for k, r in enumerate(plan.orders):
        ids = [i for i, col in enumerate(columns) if col == k + 1]
        sizes = Counter()
        for i in ids:
            sizes[graphs[i]["n_sites"]] += weights[i][k]
        label = f"{name} order {r['order']} "
        equal(label + "site counts", {c["sites"]: c["translated"] for c in r["site_counts"]},
              dict(sizes))
        equal(label + "translated", r["translated"], sum(sizes.values()))
        equal(label + "representatives", r["representatives"], r["translated"])
        equal(label + "solves", r["solves"], len(ids))
        equal(label + "weights", r["weights"], len(ids))
        equal(label + "children", r["children"], sum(weights[i][k] * len(children[i]) for i in ids))
        equal(label + "subtractions", r["subtractions"], sum(len(set(children[i])) for i in ids))

    # Exercise the production reduction path as well. Compare increments,
    # since errors at adjacent orders can cancel in the last partial sum.
    # At order ten large signed terms cancel. Accumulate the binary64
    # cluster energies times their integer weights exactly, rounding once.
    energies = [tuple(map(Fraction, isolated(name, g, child_ids, orders)))
                for g, child_ids in zip(graphs, children, strict=True)]
    result = glc.nlce(model, **args).run(threads=1)
    equal(name + " result orders", list(result.energy.orders), grades)
    worst = 0.0
    equal(name + " increment rows", len(result.energy.increments), len(grades))
    for k, values in enumerate(result.energy.increments):
        for b, (beta, actual) in enumerate(zip(BETAS, values, strict=True)):
            total = sum(w[k] * e[b] for w, e in zip(weights, energies, strict=True) if w[k])
            expected = float(total / basis)
            if not math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11):
                raise AssertionError(f"{name} order {grades[k]} beta {beta}: "
                                     f"GLC {actual}, Lincege sum {expected}")
            worst = max(worst, abs(actual - expected))
    print(f"{name} through {order}: {len(graphs)} classes, max |ΔE| {worst:.2g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true",
                        help="check higher orders on all eight lattices and expansion schemes")
    args = parser.parse_args()
    cases = {name: large if args.extended else quick for name, (quick, large) in ORDERS.items()}
    julia = shutil.which("julia")
    if not julia:
        raise SystemExit("This opt-in check needs Julia 1.11 or later on PATH")
    print(f"GLC {glc.__version__} from {glc.__file__}", flush=True)
    with tempfile.TemporaryDirectory(prefix="glc-lincege-") as directory:
        tmp = Path(directory)
        subprocess.run([julia, "--startup-file=no", "--threads=1", f"--project={HERE}",
                        HERE / "generate.jl", tmp, *(f"{c}={n}" for c, n in cases.items())],
                       env=dict(os.environ, JULIA_LOAD_PATH=os.pathsep.join(("@", "@stdlib")),
                                JULIA_NUM_PRECOMPILE_TASKS="1", OPENBLAS_NUM_THREADS="1"),
                       check=True)
        classes = rows = 0
        for name, order in cases.items():
            data = json.loads((tmp / f"{name}.json").read_text())
            check(name, order, data)
            classes += len(data["graphs"])
            rows += len(data["graphs"][0]["weights"])
        print(f"Passed {len(cases)} cases, {classes} graph classes, "
              f"{rows} orders, {rows * len(BETAS)} energy increments")


if __name__ == "__main__":
    main()
