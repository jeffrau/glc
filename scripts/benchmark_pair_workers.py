"""Measure pair expansion time, check all physics tables, and record Linux peak RSS."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/python"))
import glc
from higher_spin_pairs import configuration


def models():
    honey = json.loads((ROOT / "examples/native" / "kitaev_111.json").read_text())
    honey["symmetry"]["enabled"] = False
    honey["expansion"].update(order=6, two_particle=True, evaluate_at=.2)
    yield "Honeycomb, Hamiltonian", copy.deepcopy(honey)
    probes = [dict(kind="spin", name="Sz", direction=[0, 0, 1]),
              dict(kind="spin", name="Sz_A", direction=[0, 0, 1], weights=[1, 0])]
    honey.update(dynamics=dict(probes=probes), observable=probes[1])
    yield "Honeycomb, two probes", honey
    square = configuration(spin=1, order=4, probe=True)
    model = square["model"]
    model.update(name="Anisotropic spin-one square lattice", dimension=2)
    model["bonds"][0]["delta"] = [1, 0]
    model["bonds"].append(dict(model["bonds"][0], delta=[0, 1]))
    square["expansion"].update(momenta=[[.21, .32]], evaluate_at=.2)
    square["observable"] = dict(kind="spin", direction=[1, 0, 0])
    yield "Square, spin one", square
    yield "Chain, spin one", configuration(spin=1, order=5, probe=True)


# Use a fresh, small parent for each CLI. The analysis process can grow much
# larger than a solver while parsing the previous sparse interaction table.
MEASURE = """
import resource, subprocess, sys, time
t = time.perf_counter()
subprocess.run([sys.argv[1], 'run', '/dev/stdin'], check=True)
print(time.perf_counter()-t, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
      file=sys.stderr)
"""


def measure(binary, cfg, threads):
    request = dict(cfg, limits=dict(cfg["limits"], threads=threads, excitation_graphs=False))
    with tempfile.TemporaryFile() as dst:
        p = subprocess.run([sys.executable, "-S", "-c", MEASURE, str(binary)],
                           input=json.dumps(glc.native_input(request)), text=True, stdout=dst, stderr=subprocess.PIPE)
        if p.returncode:
            raise RuntimeError(p.stderr)
        wall, kib = p.stderr.splitlines()[-1].split()
        dst.seek(0)
        r = json.load(dst)
    pair = r["two_particle"]
    data = {k: r[k] for k in ("series", "hopping", "bands") if k in r}
    data["two_particle"] = {k: v for k, v in pair.items()
                            if k not in {"workers", "kernel_batching", "hamiltonian_workers",
                                         "response_workers"}}
    if "dynamics" in r:
        data["dynamics"] = {k: v for k, v in r["dynamics"].items() if k != "worker_threads"}
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    return dict(cli_seconds=float(wall), rss_MiB=int(kib)/1024, seconds=r["phase_seconds"]["total"],
                phases=r["phase_seconds"], workers=pair["workers"],
                hamiltonian_workers=pair.get("hamiltonian_workers"),
                response_workers=pair.get("response_workers"),
                batching=pair.get("kernel_batching"), sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/on/glc")
    parser.add_argument("--baseline", type=Path, help="Optional pre-parallel serial CLI")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/performance/pair-workers.json")
    args = parser.parse_args()
    if args.repeat < 1 or not sys.platform.startswith("linux"):
        parser.error("Use a positive repeat count on Linux")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    result = dict(cpu=cpu, repetitions=args.repeat, cases={})
    for name, cfg in models():
        print(name, flush=True)
        case = result["cases"][name] = dict(request=cfg, runs={})
        expected = None
        if args.baseline:
            ref = case["serial_reference"] = measure(args.baseline, cfg, 1)
            expected = ref["sha256"]
            print("serial reference", round(ref["seconds"], 4), flush=True)
        workers = (1, 2, 4, 8, 16)
        for i in range(args.repeat):
            for n in workers if i % 2 == 0 else reversed(workers):
                run = measure(args.binary, cfg, n)
                if expected is None:
                    expected = run["sha256"]
                if run["sha256"] != expected:
                    raise ValueError(f"Physics table mismatch at {name}, {n} workers")
                case["runs"].setdefault(n, []).append(run)
                print(n, run["workers"], round(run["seconds"], 4), round(run["rss_MiB"], 1),
                      flush=True)
        med = {n: statistics.median(row["seconds"] for row in rows)
               for n, rows in case["runs"].items()}
        case["summary"] = {n: dict(median_seconds=med[n], speedup=med[1]/med[n],
                                   max_MiB=max(row["rss_MiB"] for row in rows))
                           for n, rows in case["runs"].items()}
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
