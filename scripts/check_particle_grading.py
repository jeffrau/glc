"""Reproduce the grading checks. Use the Release Python interface on PYTHONPATH."""
from pathlib import Path
import json
import math
import sys
import warnings

import glc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/python"))
sys.path.insert(0, str(ROOT / "scripts"))
from particle_grading import axial, rhombic


def spin_matrices(twice_spin):
    """Laboratory matrices, built independently of the solver."""
    import numpy as np
    s = twice_spin / 2
    mz = s - np.arange(twice_spin+1)
    plus = np.diag(np.sqrt((s-mz[1:])*(s+mz[1:]+1)), 1)
    return (plus+plus.T)/2, (plus-plus.T)/(2j), np.diag(mz)


def ed_errors(result, lam):
    """Exact six-state cell. The two singles and two local pair states are
    ordered by gaps for this example and the small couplings used here.
    """
    import numpy as np
    cfg = result["input"]
    a, b = spin_matrices(2), spin_matrices(1)
    eye = np.eye
    spin = [np.kron(x, eye(2))+np.kron(eye(3), y) for x, y in zip(a, b)]
    h = np.kron(-3*a[2]-.8*a[2]@a[2]-.55*(a[0]@a[1]+a[1]@a[0]),
                eye(2)) + np.kron(eye(3), -2.46*b[2])
    j = cfg["model"]["bonds"][0]["J"]
    h += lam*sum(j[u][v]*np.kron(a[u], b[v]) for u in range(3) for v in range(3))
    value, vec = np.linalg.eigh(h)
    gaps = value[1:5]-value[0]
    amplitude = np.column_stack([vec[:, 1:5].conj().T @ op @ vec[:, 0] for op in (spin[2], spin[1])])
    tensor = np.array([np.outer(row.conj(), row)/2 for row in amplitude])
    singles = result.spectrum([[0]], at=lam)[0]
    pairs = result.pair_spectrum([[0]], cutoff=5, mesh=32, at=lam)[0]
    # Eigenstates with the particles on different, disconnected cells have
    # zero local spectral weight. The two visible groups are nondegenerate.
    visible = [g for g in pairs["response"]["groups"] if np.linalg.norm(g["tensor"]) > 1e-11]
    assert len(visible) == 2 and all(g["multiplicity"] == 1 for g in visible)
    predicted = np.array(singles["band_tensors"] + [g["tensor"] for g in visible])
    predicted = predicted[..., 0]+1j*predicted[..., 1]
    return {
        "vacuum": float(abs(result.series("energy_per_cell")(lam)-value[0])),
        "magnetization": float(abs(result.series("observable_per_cell")(lam)-
                               np.vdot(vec[:, 0], spin[2] @ vec[:, 0]))),
        "singles": float(np.max(abs(np.array(singles["energies"])-gaps[:2]))),
        "pairs": float(np.max(abs(np.array([g["energy"] for g in visible])-gaps[2:]))),
        "single_tensor": float(np.max(abs(predicted[:2]-tensor[:2]))),
        "pair_tensor": float(np.max(abs(predicted[2:]-tensor[2:]))),
    }


def axial_check():
    import numpy as np
    c = axial(6)
    c["limits"].update(threads=4 if glc.has_openmp else 1)
    result = glc.run(c)
    momenta = [[k/80] for k in range(41)]
    formal = result.pair_bound_series(momenta, cutoff=18, mesh=64)
    direct = result.pair_spectrum(momenta, cutoff=48, mesh=128, at=.5)
    errors = dict(energy=0., residue=0., direct_energy=0., direct_residue=0.)
    data = []
    for (q,), point, spec in zip(momenta, formal, direct, strict=True):
        pole, = point["shells"][0]["poles"]
        assert pole["status"] == "bound" and pole["tensor_order"] == 6
        c2 = math.cos(math.pi*q)**2
        energy = np.array(pole["energy"])
        weight = np.array([t[0][0][0] for t in pole["tensor"]])
        exact = np.array([8, 0, -2*c2, 0, 0, 0, 0])
        intensity = np.array([1, 0, -c2, 0, 0, 0, 0])
        box = spec["box_energies"][0]
        w = spec["response"]["groups"][0]["tensor"][0][0][0]
        for name, value in dict(energy=max(abs(energy-exact)), residue=max(abs(weight-intensity)),
                                direct_energy=abs(box-(8-.5*c2)),
                                direct_residue=abs(w-(1-.25*c2))).items():
            assert abs(value) < 1e-12, (name, value)
            errors[name] = max(errors[name], float(value))
        data.append([q, 8-.5*c2, box, 1-.25*c2, w])
    return dict(errors=errors, order=6, coupling=.5, cutoff=18, mesh=64, box_cutoff=48,
                box_mesh=128, columns=["q", "energy", "box", "weight", "box_weight"], data=data)


def rotated_cells():
    """Cross-check grades, spectra and spin matrix elements under arbitrary rotations."""
    import numpy as np
    seed = 671920
    rng = np.random.default_rng(seed)
    error = 0.
    count = 0
    for twice_spin in (1, 2, 3, 4, 5, 6, 8, 10):
        d = twice_spin+1
        spin = spin_matrices(twice_spin)
        for case in range(8):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            number = twice_spin/2*np.eye(d) - sum(n*s for n, s in zip(axis, spin))
            _, frame = np.linalg.eigh(number)
            # No order assumption, and cases with a degeneracy above the vacuum.
            gaps = np.r_[0, rng.permutation(np.arange(1, d))].astype(float)
            if d > 2 and case == 1:
                gaps[2] = gaps[1]
            if d == 5 and case == 0:
                # The vector component of H0 vanishes by construction.
                gaps = np.array([0., 5., 3., 1., 2.])
            h0 = (frame * gaps) @ frame.conj().T
            # In half the tests an off-axis Zeeman term cancels part of onsite.
            field = rng.normal(size=3) if case % 2 else np.zeros(3)
            g = rng.normal(size=(3, 3))
            onsite = h0 + sum(n*s for n, s in zip(g.T @ field, spin))
            scale = [1e-5, 1., 1e4, 1.][case % 4]
            site = dict(twice_spin=twice_spin, onsite=onsite*scale, g=g)
            cfg = dict(model=dict(field=field*scale, sites=[site]),
                       expansion=dict(kind="high_field", two_particle=True, order=0, momenta=[]))
            auto = glc.run(cfg)
            cfg["expansion"]["particle_grading"] = [dict(number=number)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                explicit = glc.run(cfg)
            resolved = auto["two_particle"]["particle_grading"][0]
            err = max(abs(axis-resolved["axis"]))
            for run in (auto, explicit):
                row = run["two_particle"]["particle_grading"][0]
                u = np.array(row["basis"])
                u = u[..., 0] + 1j*u[..., 1]
                err = max(err, max(abs(gaps-np.array(row["gaps"])/scale)),
                          np.max(abs(abs(frame.conj().T @ u)-np.eye(d))))
                s = np.array(row["spin_from_vacuum"])
                expected = frame.conj().T @ np.column_stack([op @ frame[:, 0] for op in spin])
                err = max(err, np.max(abs(abs(s[..., 0]+1j*s[..., 1])-abs(expected))))
                if d > 2:
                    err = max(err, abs(row["double_interaction"]/scale-gaps[2]+2*gaps[1]))
            assert err < 2e-11, (twice_spin, case, err)
            count += 1
            error = max(error, float(err))
    return dict(seed=seed, cells=count, max_error=error)


def explicit_cells():
    """Generic complex onsite matrices, anisotropic exchanges and an exact cell control."""
    import numpy as np
    from check_spin_graphs import compare
    seed = 519083
    rng = np.random.default_rng(seed)
    worst = dict(coefficients=0., gaps=0., tensor=0.)
    entries = 0
    count = 24
    lam = .09
    compact = 0
    for i in range(count):
        spins = (2+i % 4, 1+(i//4) % 4)
        dims = [s+1 for s in spins]
        sites, numbers, local = [], [], []
        for d in dims:
            u, _ = np.linalg.qr(rng.normal(size=(d, d))+1j*rng.normal(size=(d, d)))
            levels = np.arange(d)*(3.+rng.uniform(-.18,.18))
            levels[1:] += rng.uniform(-.12, .12, d-1)
            local.append((u * levels) @ u.conj().T)
            numbers.append(dict(number=(u * np.arange(d)) @ u.conj().T))
            sites.append(dict(twice_spin=d-1, onsite=local[-1]))
        j = rng.uniform(-.13, .13, (3, 3))
        cfg = dict(model=dict(sites=sites, bonds=[dict(a=0, b=1, delta=[0], J=j)]),
                   expansion=dict(kind="high_field", two_particle=True, particle_grading=numbers,
                                  order=6, momenta=[[0]]),
                   dynamics=dict(probes=[dict(kind="spin", direction=v) for v in
                                         ([1, 0, 0], [0, 1, 0], [0, 0, 1])]),
                   limits=dict(max_states=512, threads=2 if glc.has_openmp else 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r = glc.run(cfg)
            cfg["limits"].update(threads=1, compact_states=False, excitation_graphs=False,
                                 reuse_response=False)
            full = glc.run(cfg)
        compact += int(r["two_particle"]["compact_solves"] > 0)
        n, err = compare(r.to_dict(), full.to_dict())
        entries += n
        worst["coefficients"] = max(worst["coefficients"], err)
        # At these fields, all one- and two-particle levels are consecutive
        # and remain isolated at the comparison coupling.
        a, b = map(spin_matrices, spins)
        ia, ib = map(np.eye, dims)
        v = sum(j[k, l]*np.kron(a[k], b[l]) for k in range(3) for l in range(3))
        h0 = np.kron(local[0], ib) + np.kron(ia, local[1])
        val, vec = np.linalg.eigh(h0 + lam*v)
        groups = r.pair_spectrum([[0]], cutoff=4, mesh=32, at=lam)[0]["response"]["groups"]
        visible = [g["energy"] for g in groups if np.linalg.norm(g["tensor"]) > 1e-10]
        assert len(visible) == 2 + (spins[1] > 1)
        gaps = val[3:3+len(visible)]-val[0]
        assert val[3+len(visible)]-val[3+len(visible)-1] > .6
        worst["gaps"] = max(worst["gaps"], float(max(abs(gaps-visible))))
        y = np.column_stack([vec[:, 3:3+len(visible)].conj().T @
                             (np.kron(a[k],ib)+np.kron(ia,b[k])) @ vec[:, 0] for k in range(3)])
        w = np.array(r["two_particle"]["momenta"][0]["total_tensor_series"])
        calc = np.polynomial.polynomial.polyval(lam, w[..., 0]+1j*w[..., 1])
        worst["tensor"] = max(worst["tensor"], float(np.max(abs(calc-y.conj().T@y/2))))
    assert compact == count
    assert worst["gaps"] < 1e-8 and worst["tensor"] < 1e-8, worst
    return dict(seed=seed, cells=count, order=6, coupling=lam, checked_numbers=entries,
                errors=worst)


def connected_chain():
    """An alternating chain with reversed bonds, a bond probe and site inversion."""
    from check_spin_graphs import compare
    cfg = rhombic(3)
    cfg["model"]["sites"][1]["g"][2][2] = 1.15
    j = cfg["model"]["bonds"][0]["J"]
    cfg["model"]["bonds"].append(dict(a=1, b=0, delta=[1], J=list(map(list,zip(*j)))))
    cfg["expansion"]["momenta"] = [[0], [.153], [.5]]
    cfg["dynamics"]["probes"].append(dict(kind="bond", bond_indices=[0,1],
                             tensor=[[.4, .3, 0], [.3, -.1, .2], [0, .2, .45]]))
    cfg["limits"] = dict(threads=4 if glc.has_openmp else 1, max_states=4096)
    cfg["symmetry"] = dict(enabled=True, action="explicit", require_reduction=True,
                           generators=[dict(rotation=[[-1,0,0], [0,1,0], [0,0,1]])])

    report = glc.symmetry(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = glc.run(cfg)
        cfg["symmetry"] = dict(enabled=False)
        cfg["limits"].update(threads=1, compact_states=False, excitation_graphs=False,
                             reuse_response=False)
        full = glc.run(cfg)
    assert result["symmetry"]["verified_operations"] == report["verified_operations"] == 2
    assert result["symmetry"]["clusters_reused"] > 0
    assert result["two_particle"]["compact_solves"] > 0
    n, error = compare(result.to_dict(), full.to_dict())
    return dict(order=3, checked_numbers=n, max_error=error,
                clusters_reused=result["symmetry"]["clusters_reused"])


def all_assignments():
    """Every grade assignment on the five excited states of a spin 5/2."""
    from itertools import permutations
    import numpy as np
    d = 6
    u = np.exp(2j*np.pi*np.outer(np.arange(d), np.arange(d))/d) / math.sqrt(d)
    h = (u * np.arange(d)) @ u.conj().T
    probes = []
    for v in u.T[1:]:
        op = np.outer(v, u[:, 0].conj())
        probes.append(dict(kind="onsite", matrices=[op+op.conj().T]))
    cfg = dict(model=dict(sites=[dict(twice_spin=d-1, onsite=h)]),
               expansion=dict(kind="high_field", order=0, two_particle=True, momenta=[[0]]),
               dynamics=dict(probes=probes))
    count, worst = 0, 0.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Explicit particle grading")
        for order in permutations(range(1, d)):
            # Column j of u has energy j. Assign particle numbers in this
            # basis, then transform the number operator into laboratory axes.
            number = (u * np.array([0, *order])) @ u.conj().T
            cfg["expansion"]["particle_grading"] = [dict(number=number)]
            r = glc.run(cfg)
            row, = r["two_particle"]["particle_grading"]
            gaps = np.argsort([0, *order])
            worst = max(worst, float(max(abs(gaps - row["gaps"]))),
                        abs(row["double_interaction"]-gaps[2]+2*gaps[1]))
            for i, n in enumerate(order):
                for target, label in enumerate(("one", "two"), start=1):
                    weight = r.series(f"{label}_particle_weight_q0_probe{i}").coefficients[0]
                    worst = max(worst, abs(weight - float(n == target)))
            count += 1
    assert count == 120 and worst < 1e-12
    return dict(twice_spin=d-1, assignments=count, probes=len(probes), max_error=float(worst))


def rotated_chain():
    """Change the spin coordinates independently on both sublattices."""
    import numpy as np
    axes = [(1., -2., .3), (.25, .4, -1.3)]
    j = np.array([[-.25, .03, .07], [-.02, -.17, .05], [.04, -.11, .19]])
    k = np.array([[.14, .05, -.08], [.11, -.04, .04], [-.07, -.03, .13]])
    momenta = [[0], [.17], [.32], [.5]]

    def solve(rotated):
        sites, rotations, probes = [], [], [[], [], []]
        for i, gaps in enumerate(([0, 3, 5.8], [0, 3.34, 6.7, 9.2])):
            spin = spin_matrices(len(gaps)-1)
            angles, vec = np.linalg.eigh(sum(x*s for x, s in zip(axes[i], spin)))
            u = (vec*np.exp(-1j*angles))@vec.conj().T if rotated else np.eye(len(gaps))
            operators = [u @ s @ u.conj().T for s in spin]
            for p, op in zip(probes, operators):
                p.append(op)
            rotations.append(np.array([[np.vdot(x, op).real/np.vdot(x, x).real
                                        for op in operators] for x in spin]))
            sites.append(dict(twice_spin=len(gaps)-1, position=[i*.41],
                              onsite=(u * gaps) @ u.conj().T))
        a, b = rotations
        cfg = dict(model=dict(sites=sites, bonds=[dict(a=0, b=1, delta=[0], J=a @ j @ b.T),
                                                dict(a=1, b=0, delta=[1], J=b @ k @ a.T)]),
                   expansion=dict(kind="high_field", two_particle=True, order=3, momenta=momenta),
                   dynamics=dict(probes=[dict(kind="onsite", matrices=p) for p in probes]),
                   limits=dict(max_states=4096))
        return glc.run(cfg)

    original, rotated = solve(False), solve(True)
    errors = {}
    for key in ("dynamics", "two_particle"):
        def tensor(run):
            return np.array([p["total_tensor_series"] for p in run[key]["momenta"]])
        errors[key] = float(np.max(abs(tensor(original) - tensor(rotated))))
    for key, method, kwargs, attr in (("single", "spectrum", {}, "energies"),
                                       ("pair", "pair_spectrum", {"cutoff": 5, "mesh": 32},
                                        "box_energies")):
        def levels(run):
            return np.array([p[attr] for p in getattr(run, method)(momenta, at=.3, **kwargs)])
        errors[key] = float(np.max(abs(levels(original) - levels(rotated))))
    assert max(errors.values()) < 1e-11, errors
    return dict(order=3, coupling=.3, errors=errors)


def plot(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.style.use(ROOT / "scripts/default.mplstyle")
    fig = plt.figure(figsize=(6.3, 5.25))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    a, b, c = [fig.add_subplot(g) for g in (grid[0, 0], grid[0, 1], grid[1, :])]
    q, e, energy, w, intensity = np.transpose(data["axial"]["data"])
    for ax, ref, values, title, label in (
            (a, e, energy, r"(a)  Axial chain, $S=1$", r"Pair energy $E$"),
            (b, w, intensity, r"(b)  Quadrupole response", r"Pole weight $I$")):
        ax.plot(q, ref, color="k", lw=1.4, label="Exact")
        ax.plot(q, values, "o", markevery=3, mfc="white", mew=1.1, label="Order 6")
        ax.set(xlabel=r"$q$ (r.l.u.)", xlim=(-.017, .517), ylabel=label)
        ax.set_title(title, loc="left")
    a.legend(loc="upper left", handlelength=1.6, handletextpad=.5, borderaxespad=.1)
    b.text(.94, .075, r"$\lambda=0.5$", transform=b.transAxes, ha="right")
    series = data["rhombic"]["errors"]
    orders = sorted(series)
    for key, sym, label in (("pairs", "o", "Pair energies"), ("pair_tensor", "s", "Pair weights"),
                            ("magnetization", "^", "Magnetization")):
        c.semilogy(orders, [series[n][key] for n in orders], "-"+sym, label=label,
                   lw=1.3, ms=4, mfc="white", mew=1.15)
    c.set_title(r"(c)  Rhombic $S=1,\frac{1}{2}$ cell against exact diagonalization, $\lambda=0.32$",
                loc="left")
    c.set(xlabel=r"Series order $N$", xticks=orders, ylabel="Absolute error",
          yticks=10.**np.arange(-13, -1, 2))
    c.legend(loc="upper right", handlelength=1.6, handletextpad=.5)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)


def main():
    lam = .32
    errors = {}
    for order in range(1, 9):
        r = glc.run(rhombic(order))
        errors[order] = ed_errors(r, lam)
    assert max(errors[8].values()) < 5e-11
    results = dict(axial=dict(input=axial(6), **axial_check()),
                   rhombic=dict(input=rhombic(8), coupling=lam, errors=errors,
                                pair_cutoff=5, pair_mesh=32),
                   rotations=rotated_cells(), permutations=all_assignments(),
                   random_cells=explicit_cells(), chain=connected_chain(),
                   rotated_chain=rotated_chain())
    results["axial"]["input"]["limits"]["threads"] = 4 if glc.has_openmp else 1
    path = ROOT / "benchmarks/validation/particle-grading"
    path.with_suffix(".json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    plot(results, path)
    print("Axial", results["axial"]["errors"])
    print("Rhombic", errors[8])
    for key in ("rotations", "permutations", "random_cells", "chain", "rotated_chain"):
        print(key, results[key])


if __name__ == "__main__":
    main()
