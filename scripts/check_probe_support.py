"""Compare the higher-spin response with the conservative compact support."""
import argparse
import copy
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from benchmark_pair_workers import MEASURE, configuration
from check_spin_graphs import compare

ROOT = Path(__file__).resolve().parents[1]


def cases(order, twice_spin, threads):
    c = configuration(twice_spin, order, True)
    c["limits"]["threads"] = threads
    c["expansion"].update(momenta=[[.173], [.5]], evaluate_at=.12)
    q = c.pop("dynamics")["probes"][0]
    x = dict(kind="spin", direction=[1, 0, 0], name="Sx")
    b = dict(kind="bond", bond_indices=[0], tensor=[[1, 0, 0], [0, -1, 0], [0, 0, 0]], name="B")
    for name, probes in [("None", []), ("Sx", [x]), ("Q", [q]), ("Sx + Q", [x, q]),
                         ("B", [b]), ("Sx + Q + B", [x, q, b])]:
        yield name, dict(c, dynamics=dict(probes=probes)) if probes else c


def run(binary, cfg):
    with tempfile.TemporaryFile() as dst:
        p = subprocess.run([sys.executable, "-S", "-c", MEASURE, str(binary)], input=json.dumps(cfg),
                           text=True, stdout=dst, stderr=subprocess.PIPE)
        if p.returncode:
            raise RuntimeError(p.stderr)
        wall, kib = p.stderr.splitlines()[-1].split()
        dst.seek(0)
        r = json.load(dst)
    t = r["two_particle"]
    row = dict(seconds=r["phase_seconds"]["total"], cli_seconds=float(wall),
               rss_MiB=int(kib)/1024, states=t["largest_cluster_states"],
               history=t["largest_pair_history_entries"], support=t.get("probe_support"),
               workers=t["workers"], kernels=t["kernel_batching"]["evaluated_kernels"])
    return r, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/on/glc")
    parser.add_argument("--baseline", type=Path, help="Optional separate pre-optimization CLI")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--twice-spin", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/validation/probe-support.json")
    args = parser.parse_args()
    if args.repeat < 1 or args.twice_spin < 2 or not sys.platform.startswith("linux"):
        parser.error("Use a positive repeat count and spin >= 1 on Linux")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    data = dict(cpu=cpu, threads=args.threads, repeats=args.repeat, cases={},
                baseline="separate CLI" if args.baseline else "pair_probe_pruning=false")
    for name, cfg in cases(args.order, args.twice_spin, args.threads):
        old = copy.deepcopy(cfg)
        if not args.baseline:
            old["limits"]["pair_probe_pruning"] = False
        item = dict(request=cfg, before=[], after=[], max_abs_error=0)
        ref = None
        for i in range(args.repeat):
            for mode in (["after", "before"] if i % 2 else ["before", "after"]):
                result, record = (run(args.binary, cfg) if mode == "after" else
                                  run(args.baseline or args.binary, old))
                item[mode].append(record)
                if ref is None:
                    ref = result
                    continue
                entries, error = compare(ref, result)
                item["checked_numbers"] = entries
                item["max_abs_error"] = max(item["max_abs_error"], error)
        if "+" in name:
            separate = copy.deepcopy(cfg)
            separate["limits"]["reuse_response"] = False
            item["separate"] = []
            for _ in range(args.repeat):
                result, record = run(args.binary, separate)
                item["separate"].append(record)
                _, error = compare(ref, result)
                item["max_abs_error"] = max(item["max_abs_error"], error)
        data["cases"][name] = item
        print(name, *(round(median(r["seconds"] for r in item[k]), 4)
                      for k in ("before", "after")), item["max_abs_error"], flush=True)
    args.output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
