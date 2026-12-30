"""Verify spin graph equivalence against independent finite solves, including complex probes."""
import argparse
import copy
import json
import math
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
J = [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]]
Z = dict(kind="spin", direction=[0, 0, 1])
B = dict(kind="bond", bond_indices=[0, 1], tensor=[[1, 0, 0], [0, -1, 0], [0, 0, 0]])


def example(name, n):
    c = json.loads((ROOT / "examples/native" / f"{name}.json").read_text())
    c["expansion"]["order"] = n
    c["symmetry"] = dict(enabled=False)
    c.setdefault("limits", {}).update(max_states=4096, selection_rules=False)
    return c


def square(n, pairs=True, probes=()):
    c = example("tfim_square", n)
    c["expansion"]["two_particle"] = pairs
    if probes:
        c["dynamics"] = dict(probes=list(probes))
    return c


def anisotropic(n):
    c = square(n)
    c["model"].update(name="Anisotropic spin-one square", field=[0, 0, 2],
                      sites=[dict(twice_spin=2)])
    for bond in c["model"]["bonds"]:
        bond["J"] = J
    q = dict(kind="onsite", name="Q", matrices=[[[0, 0, 1], [0, 0, 0], [1, 0, 0]]])
    c["dynamics"] = dict(probes=[q, dict(kind="spin", direction=[0, 1, 0])])
    c["expansion"]["momenta"] = [[.21, .32]]
    return c


def cases(extended):
    y = dict(kind="spin", direction=[0, 1, 0])
    yield "Ising, hopping", square(6 if extended else 4, False, [y, Z]), "excitation"
    yield "Ising, pairs", square(5 if extended else 4), "pair"
    yield "Ising, bond response", square(4 if extended else 3, False, [B, Z]), "rooted"
    yield "Ising, pair response", square(4 if extended else 3, True, [B, Z]), "pair"
    yield "Spin one, pairs", anisotropic(4 if extended else 3), "pair"
    c = example("kitaev_111", 5 if extended else 3)
    c["expansion"]["two_particle"] = True
    c["dynamics"] = dict(probes=[Z, dict(Z, weights=[1, 0])])
    c["observable"] = c["dynamics"]["probes"][1]
    yield "Kitaev, two probes", c, "pair"
    if extended:
        return
    # On an Ising reference all internal H0 bonds count, even if a
    # perturbation never acts on them. Include the external spectators.
    c = example("neel_square", 3)
    c["expansion"]["algorithm"] = "clusters"
    yield "Neel, frozen neighbours", c, "excitation"
    c = example("tfim_square_ordered", 4)
    c["expansion"].update(algorithm="clusters", excitations=True, momenta=[[.17, .28]])
    c["dynamics"] = dict(probes=[Z, y])
    yield "Ising onsite perturbation", c, "excitation"
    c = example("spin_one_multilevel", 3)
    c["model"]["bonds"].append(dict(c["model"]["bonds"][0], delta=[-1]))
    c["limits"]["max_states"] = 256
    yield "Multilevel hopping", copy.deepcopy(c), "rooted"
    c["expansion"]["excitation_levels"] = [[1, 2], [1]]
    yield "Unequal retained levels", c, "rooted"
    # Alternate AB and BA listings of precisely the same oriented coupling.
    # The short and long sides of a pair have different local dimensions.
    c = anisotropic(2)
    c["model"].update(sites=[dict(twice_spin=1), dict(twice_spin=2, position=[.5, .5, 0])],
                      bonds=[dict(a=0, b=1, delta=[0, 0], J=J),
                             dict(a=1, b=0, delta=[1, 0], J=list(map(list, zip(*J)))),
                             dict(a=0, b=1, delta=[0, -1], J=J)])
    c["dynamics"]["probes"] = [y, y, dict(Z, weights=[1, 0]),
                                dict(B, tensor=J, bond_indices=[0, 2]),
                                dict(B, tensor=list(map(list, zip(*J))), bond_indices=[1])]
    yield "Mixed spin, reversed probes", copy.deepcopy(c), "pair"
    c["limits"]["compact_states"] = False
    yield "Mixed spin, full basis", copy.deepcopy(c), "pair"
    c["limits"]["reuse_response"] = False
    yield "Independent root control", c, "pair"
    c = square(3, True, [B, y])
    c["model"]["sites"].append(dict(twice_spin=1, position=[.4, .2, 0]))
    c["model"]["bonds"] += [dict(b, a=1, b=1) for b in c["model"]["bonds"]]
    c["dynamics"]["probes"] = [dict(y, weights=[1, -2]), dict(Z, weights=[1, 0])]
    yield "Inequivalent insertions", c, "pair"


def run(binary, cfg, threads, graphs):
    limits = dict(cfg["limits"], threads=threads, excitation_graphs=graphs)
    proc = subprocess.run([binary, "run", "/dev/stdin"], input=json.dumps(dict(cfg, limits=limits)),
                          text=True, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-700:])
    return json.loads(proc.stdout)


def compare(a, b):
    """Compare dense tables and the union of sparse physical addresses."""
    count, largest = 0, 0.

    def check(x, y):
        nonlocal count, largest
        if isinstance(x, dict):
            assert x.keys() == y.keys(), (x.keys(), y.keys())
            for k in x:
                check(x[k], y[k])
        elif isinstance(x, list):
            for u, v in zip(x, y, strict=True):
                check(u, v)
        elif isinstance(x, (float, int)):
            error = abs(x-y)
            assert math.isfinite(error) and error <= 2e-12*(1+abs(x)), (x, y)
            largest = max(largest, error)
            count += 1
        else:
            assert x == y, (x, y)

    def sparse(result):
        p = result.get("two_particle", {})
        types = [(t["a"], t["b"], tuple(t["relative"])) for t in p.get("pair_types", [])]
        out = {}

        def insert(k, row):
            assert k not in out
            out[k] = row["coefficients"]

        for h in result["hopping"]:
            insert(("hop", h["a"], h["b"], tuple(h["delta"])), h)
        for h in p.get("interaction", []):
            insert(("pair", types[h["row"]], types[h["column"]], tuple(h["displacement"])), h)
        for i, probe in enumerate(p.get("probes", [])):
            for h in probe["transition_amplitudes"]:
                insert(("pair probe", i, types[h["row"]], h["component"],
                        tuple(h["displacement"])), h)
        for i, probe in enumerate(result.get("dynamics", {}).get("probes", [])):
            for h in probe["transition_amplitudes"]:
                insert(("probe", i, h["a"], h["b"], tuple(h["delta"])), h)
        return out

    for k in ("series", "bands", "excitation_flavors"):
        check(a.get(k), b.get(k))
    for k in ("two_particle", "dynamics"):
        check(a.get(k, {}).get("momenta"), b.get(k, {}).get("momenta"))
    left, right = sparse(a), sparse(b)
    zero = [[0, 0]]*(a["computed_order"]+1)
    for key in left.keys() | right.keys():
        check(left.get(key, zero), right.get(key, zero))
    return count, largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/glc")
    parser.add_argument("--baseline", type=Path, help="Independent pre-graph CLI")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    records = {}
    for name, cfg, stage in cases(args.extended):
        times = {"off": [], "on": []}
        expected = run(args.baseline, cfg, 1, False) if args.baseline else None
        worst = checks = 0
        for rep in range(args.repeat):
            for enabled in ((True, False) if rep % 2 else (False, True)):
                r = run(args.binary, cfg, args.threads, enabled)
                times["on" if enabled else "off"].append(r["phase_seconds"]["total"])
                if expected is None:
                    expected = r
                n, err = compare(expected, r)
                worst = max(worst, err)
                checks += n
                if enabled:
                    graphs = r["topological_graphs"]
                    s = graphs[stage]
                    assert s["requests"] == s["reused"] + s["solves"]
                    if stage == "pair" and cfg["limits"].get("reuse_response", True):
                        assert s["solves"] == r["two_particle"]["kernel_batching"]["evaluated_kernels"]
                    if name in ("Ising, pairs", "Ising, hopping") and not args.extended:
                        assert (s["requests"], s["solves"]) == (118, 8), s
                else:
                    assert "topological_graphs" not in r
        ratio = statistics.median(times["off"])/statistics.median(times["on"])
        print(name, s["requests"], s["solves"], f"{ratio:.2f}x", f"{worst:.3g}", flush=True)
        records[name] = dict(request=cfg, stage=stage, graphs=graphs, times=times, speedup=ratio,
                             compared_numbers=checks, max_abs_difference=worst)
    if args.report:
        args.report.write_text(json.dumps(dict(threads=args.threads, cases=records), indent=2)+"\n")


if __name__ == "__main__":
    main()
