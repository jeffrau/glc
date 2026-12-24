"""Black-box checks for enabled and disabled builds, independent of heavy inventories."""

import argparse
from fractions import Fraction as F
import json
from math import comb
from pathlib import Path
import subprocess
import tempfile


def tensor(x=0, y=0, z=0):
    return [[x, 0, 0], [0, y, 0], [0, 0, z]]


def bond(i, j, x=0, y=0, z=0):
    return {"a": i, "b": j, "delta": [0], "J": tensor(x, y, z)}


def static(n, bonds, order):
    return {
        "model": {"field": [0, 0, 1], "sites": [{} for _ in range(n)], "bonds": bonds},
        "expansion": {
            "kind": "ising",
            "algorithm": "sites",
            "order": order,
            "reference_axes": [[0, 0, 1]] * n,
        },
        "observable": {"kind": "moment"},
    }


def thermal(order):
    return {"model": {"sites": [{}]}, "expansion": {"kind": "high_temperature", "order": order}}


def run(p, *opts, failure=None):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "input.json")
        path.write_text(p if isinstance(p, str) else json.dumps(p))
        proc = subprocess.run([CLI, "run", path, *opts], capture_output=True, text=True)
        if failure:
            assert proc.returncode and not proc.stdout and failure in proc.stderr, proc
            return
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)


def exact(p, *opts, **kwargs):
    return run(p, "--arithmetic", "rational", *opts, **kwargs)


def coefficients(data, key, order):
    entry = data["series"][key + "_per_site"]
    assert entry["known_order"] == order
    c = list(map(F, entry["coefficients"]))
    assert len(c) == order + 1 and list(map(str, c)) == entry["coefficients"]
    return c


def dimer():
    return static(2, [bond(0, 1, "6/5", "1/5", 1)], 16)


def static_checks():
    p = dimer()
    data = exact(p)
    energy = coefficients(data, "energy", 16)
    moment = coefficients(data, "observable", 16)
    for n in range(17):
        k = n // 2
        ref = F((-1) ** k * comb(2 * k, k), 2 * 64**k) if n % 2 == 0 else 0
        assert moment[n] == ref
        assert energy[n] == (F(-3, 8) if not n else 0 if n % 2 else ref / (n - 1))
    p["observable"] = {"kind": "bond", "bond_indices": [0], "tensor": tensor("6/5", "1/5")}
    response = coefficients(exact(p, "--order", "15"), "observable", 15)
    assert response == [(k + 1) * energy[k + 1] for k in range(16)]
    p["model"]["field"] = [0, 0, 0]
    exact(p, failure="unstable Ising reference")
    # A degenerate ground pattern passes the cell screen but a reachable
    # zero denominator still has to fail in the recursion.
    p["model"]["bonds"][0]["J"][2][2] = -1
    exact(p, failure="zero energy denominator")
    p = static(3, [bond(0, 1, 1), bond(1, 2, 1), bond(0, 2)], 2)
    p["observable"] = {"kind": "bond", "bond_indices": [2], "tensor": tensor(1)}
    assert coefficients(exact(p), "observable", 2) == [0, 0, F(1, 128)]
    p["observable"]["bond_indices"] = [2, 2]
    assert coefficients(exact(p), "observable", 2)[2] == F(1, 64)
    p = static(3, [bond(0, 1, 1), bond(1, 2, 1), bond(0, 2, z=-2)], 3)
    p["model"]["sites"][0] = p["model"]["sites"][2] = {"g": tensor()}
    for compact in [True, False]:
        p["limits"] = {"compact_states": compact}
        exact(p, failure="zero energy denominator")
    p = static(2, [bond(0, 1, 1)], 2)
    p["model"]["field"] = [0, 0, -1]
    exact(p, failure="unstable Ising reference")
    for key, val in [
        ("algorithm", "clusters"),
        ("excitation_levels", "all"),
        ("momenta", []),
        ("evaluate_at", 1),
    ]:
        p = dimer()
        p["expansion"][key] = val
        exact(p, failure=key)
    for key in ("exact_workspace_bytes", "exact_retained_bytes", "max_states", "max_clusters"):
        p = dimer()
        p["limits"] = {key: 1}
        exact(p, failure=key)


def excitations(threads):
    p = dimer()
    p["expansion"].update(excitations=True, order=10)
    r = exact(p)
    terms = {(t["a"], t["b"]): list(map(F, t["coefficients"])) for t in r["hopping"]}
    # P is the complete odd block. Diagonal shift = minus the vacuum shift.
    energy = coefficients(r, "energy", 10)
    assert terms[0, 0] == terms[1, 1] == [F(1, 2)] + [-2 * v for v in energy[1:]]
    assert terms[1, 0] == terms[0, 1] == [0, F(7, 20)] + [0] * 9
    assert "series" not in r["bands"][0]
    p["limits"] = {"exact_kernel": "direct"}
    exact(p, failure="limits.exact_kernel")

    # The infinite transverse Ising chain has dispersion
    # sqrt(1+2*lambda*cos(2*pi*q)+lambda^2) for this choice of units.
    p = static(1, [dict(bond(0, 0, 2), delta=[1])], 8)
    p["expansion"].update(
        excitations=True, momenta=[[0, 0, 0], ["1/4", 0, 0], ["1/2", 0, 0], ["1/5", 0, 0]]
    )
    p["limits"] = {"threads": threads, "max_states": 1024}
    r = exact(p)
    for b, ref in zip(
        r["bands"],
        [
            [1, 1] + [0] * 7,
            [1, 0, F(1, 2), 0, F(-1, 8), 0, F(1, 16), 0, F(-5, 128)],
            [1, -1] + [0] * 7,
        ],
    ):
        assert list(map(F, b["series"]["coefficients"])) == ref
    assert "series" not in r["bands"][-1]
    p["expansion"].update(momenta=[["1/2"]], evaluate_at="1/3")
    assert exact(p)["bands"][0]["truncated_energy_exact"] == "2/3"
    p["expansion"]["momenta"] = [[]]
    exact(p, failure="momenta")
    assert sorted(h["delta"][0] for h in r["hopping"]) == list(range(-8, 9))

    # A triple flip at cost 3 resonates with one of the retained states.
    p = static(3, [bond(0, 1, 1, 0, -4), bond(1, 2, 1)], 3)
    p["expansion"]["excitations"] = True
    for compact in (False, True):
        p["limits"] = {"compact_states": compact}
        exact(p, failure="one-particle resonance")
    p["model"]["bonds"][0]["J"] = tensor(1, 0, -1)
    p["model"]["sites"][0]["g"] = tensor(1, 1, 2)
    p["expansion"].update(order=7, evaluate_at=0.3)
    p["limits"] = {"compact_states": True}
    # Unequal retained energies require the metric commutator with H0.
    r = exact(p)
    numeric = run(p)
    for x, y in zip(r["bands"][0]["energies"], numeric["bands"][0]["energies"], strict=True):
        assert abs(x - y) < 1e-12
    p["limits"]["compact_states"] = False
    assert exact(p)["hopping"] == r["hopping"]

    p = json.loads(
        (Path(__file__).resolve().parents[1] / "examples/native/neel_square_sites.json").read_text()
    )
    p["expansion"]["order"] = 6
    p["limits"] = {"threads": threads}
    r = exact(p)
    for b, want in zip(r["bands"], ["137/432", "-43/432", "23/432"], strict=True):
        assert b["series"]["coefficients"][4] == want
    for flags in [
        {"compact_states": False},
        {"selection_rules": False},
        {"kernel_cache_bytes": 0},
        {"site_orbits": False},
        {"worker_batch_size": 1},
    ]:
        p["limits"] = flags
        alt = exact(p)
        assert alt["series"] == r["series"]
        assert alt["hopping"] == r["hopping"]
    p = thermal(4)
    p["expansion"]["excitations"] = True
    exact(p, failure="excitations")


def square(threads):
    path = Path(__file__).resolve().parents[1] / "examples/native/neel_square_sites.json"
    p = json.loads(path.read_text())
    e = p["expansion"]
    for field in ("excitations", "evaluate_at", "momenta"):
        del e[field]
    e.update(order=6)
    p["limits"] = {"threads": threads}
    baseline = exact(p)
    assert coefficients(baseline, "energy", 6)[:5] == [F(-1, 2), 0, F(-1, 6), 0, F(1, 1080)]
    assert coefficients(baseline, "observable", 6)[:5] == [F(1, 2), 0, F(-1, 9), 0, F(-4, 225)]
    for limits in [
        {"exact_kernel": "direct"},
        {"selection_rules": False},
        {"worker_batch_size": 1},
        {"kernel_cache_bytes": 0},
        {"kernel_cache_bytes": 100},
        {"compact_states": False},
        {"site_orbits": False},
        {"threads": 1},
    ]:
        p["limits"] = limits
        assert exact(p)["series"] == baseline["series"]
    # Break point-group symmetry by far less than a floating tensor tolerance.
    p["model"]["bonds"][0]["J"][2][2] = "1.000000000000000000000000000000000001"
    near = exact(p)
    if baseline["symmetry"]["verified_operations"] > 1:
        assert near["symmetry"]["verified_operations"] < baseline["symmetry"]["verified_operations"]
    assert near["series"] == exact(p, "--no-symmetry")["series"] != baseline["series"]


def inputs():
    p = dimer()
    p["expansion"]["arithmetic"] = "rational"
    text = json.dumps(p).replace('"6/5"', "1.20e+0").replace('"1/5"', "0.20000000000000001")
    r = run(text, "--order", "4")
    assert r["input"]["expansion"]["order"] == 4
    assert r["input"]["model"]["bonds"][0]["J"][1][1] == "20000000000000001/100000000000000000"
    assert run(r["input"])["series"] == r["series"]
    run(text.replace('"order":', '"order":3,"order":'), failure="duplicate")
    run(text.replace("1.20e+0", "1e999999"), failure="exponent")
    run(text.replace("1.20e+0", '"1/0"'), failure="zero denominator")
    run(text.replace("1.20e+0, 0", "1.20e+0, 1e-400"), failure="J[0][1]")
    for t in ["1e-400", "123456789123456789123456789"]:
        r = run(text.replace("1.20e+0", t), "--order", "2")
        assert r["input"]["model"]["bonds"][0]["J"][0][0] == str(F(t))


def thermal_checks():
    p = thermal(6)
    p["model"]["field"] = [2, 0, 0]
    p["observable"] = {"kind": "spin"}
    result = exact(p)
    assert coefficients(result, "energy", 5) == [0, -1, 0, F(1, 3), 0, F(-2, 15)]
    assert coefficients(result, "susceptibility", 5) == [0, F(1, 4), 0, F(-1, 12), 0, F(1, 30)]
    p["observable"]["direction"] = [1, 0, 0]
    assert coefficients(exact(p), "observable", 5) == [0, F(1, 2), 0, F(-1, 6), 0, F(1, 15)]
    p = thermal(8)
    p["model"]["sites"].append({})
    p["model"]["bonds"] = [bond(0, 1, 1, 1, 1)]
    result = exact(p)
    assert result["series"]["entropy_over_kB_per_site"]["log_offset"] == {
        "argument": "4",
        "multiplier": "1/2",
    }
    assert coefficients(result, "heat_capacity_over_kB", 8)[2] == F(3, 32)
    p["observable"] = {"kind": "spin", "weights": [1, -1]}
    baseline = exact(p)
    p["limits"] = {"sector_blocks": False, "thermal_half_powers": False, "kernel_cache_bytes": 0}
    assert exact(p)["series"] == baseline["series"]
    p = thermal(8)
    p["model"]["bonds"] = [dict(bond(0, 0, 1, 1, 1), delta=[1])]
    p["observable"] = {"kind": "spin"}
    p["limits"] = {"max_states": 1024}
    fast = exact(p)
    assert fast["bridge_zero_proofs"] > 0 and fast["fixed_width_kernels"] > 0
    p["limits"].update(exact_kernel="gmp", selection_rules=False)
    slow = exact(p)
    assert slow["fixed_width_kernels"] == 0 and slow["series"] == fast["series"]
    p["model"]["bonds"][0]["J"] = tensor(10**18, 10**18, 10**18)
    p["limits"] = {"max_states": 1024}
    wide = exact(p, "--order", "4")
    assert wide["max_kernel_integer_bits"] > 128
    assert wide["fixed_width_kernels"] < wide["evaluated_kernels"]
    # Odd and even signed moments cross the native word boundary.
    p["model"]["bonds"][0]["J"] = tensor(1 << 19, 1 << 19, 1 << 19)
    wide = exact(p, "--order", "5")
    assert 64 < wide["max_kernel_integer_bits"] <= 127
    p["limits"]["exact_kernel"] = "gmp"
    gmp = exact(p, "--order", "5")
    assert gmp["series"] == wide["series"]
    assert gmp["wide_accumulator_kernels"] == 0
    assert wide["wide_accumulator_kernels"] <= wide["fixed_width_kernels"]
    p = thermal(32)
    p["limits"] = {"max_states": 262144}
    p["model"]["bonds"] = [dict(bond(0, 0, 2, 2), delta=[1])]
    r = exact(p)
    # Exact Brillouin-zone average of sech^2(beta cos(k)) cos(k)^2.
    t = [F(0), F(1)]
    ref = [0, 0]
    for n in range(2, 33):
        ref.append(F(comb(n, n // 2), 2**n) * (n - 1) * t[n - 1] if n % 2 == 0 else 0)
        t.append(-sum(t[k] * t[n - 1 - k] for k in range(n)) / n)
    assert r["xx_path_kernels"] == 16
    assert coefficients(r, "heat_capacity_over_kB", 32) == ref
    p["limits"]["thermal_half_powers"] = False
    assert coefficients(exact(p, "--order", "10"), "heat_capacity_over_kB", 10) == ref[:11]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("binary")
    a.add_argument("enabled")
    a.add_argument("threads", type=int)
    args = a.parse_args()
    CLI = args.binary
    if args.enabled == "ON":
        inputs()
        static_checks()
        excitations(args.threads)
        square(args.threads)
        thermal_checks()
    else:
        exact(dimer(), failure="-DGLC_WITH_EXACT=ON")
