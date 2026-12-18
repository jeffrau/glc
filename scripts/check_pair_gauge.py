"""Compare the Trebst et al. exponential transformation with production PCAT.

A four-site unit cell with no intercell exchange makes the linked result a
complete finite-system block. Use only public GLC output on the PCAT side.
Run with PYTHONPATH=build/on/python python scripts/check_pair_gauge.py.
"""
from itertools import combinations
from functools import reduce
import json

import numpy as np
import glc


ORDER = 6
N = 4
BONDS = [(0, 1, .8, .7, -.4, .3), (1, 2, -.5, .6, .3, .2),
         (2, 3, .4, -.7, .1, -.2), (0, 2, -.3, .2, .3, .5)]
WEIGHTS = [1., -.4, .25, .8]
PAIRS = list(combinations(range(N), 2))


def constant(a):
    series = np.zeros((ORDER+1, *a.shape), dtype=complex)
    series[0] = a
    return series


def mul(a, b):
    return np.array([sum(a[i] @ b[n-i] for i in range(n+1)) for n in range(ORDER+1)])


def adj(a):
    return a.conj().swapaxes(-1, -2)


def power_series(x, coefficients):
    # x starts at order one or higher.
    power = constant(np.eye(x.shape[1]))
    out = power.copy()
    for factor in coefficients:
        power = mul(power, x)
        out += factor * power
    return out


def exp(s):
    from math import factorial
    return power_series(s, (1/factorial(i) for i in range(1, ORDER+1)))


def multiblock():
    def site(i, op):
        return reduce(np.kron, [op if a == i else np.eye(2) for a in reversed(range(N))])

    x = [site(i, np.array([[0, 1], [1, 0]])/2) for i in range(N)]
    z = [site(i, np.diag([.5, -.5])) for i in range(N)]
    grade = np.array([bin(i).count("1") for i in range(2**N)])
    h = constant(np.diag(grade))
    for a, b, xx, xz, zx, zz in BONDS:
        h[1] += (xx*x[a] @ x[b] + xz*x[a] @ z[b] + zx*z[a] @ x[b] + zz*z[a] @ z[b])
    q = sum(w*(.3*x[i] + .8*z[i]) for i, w in enumerate(WEIGHTS))

    # O=exp(S), S_nn=0. At order n the remaining change to O^T H O is
    # [H0,S_n]. Solve for all off-block entries, including grades 3 and 4.
    s = np.zeros_like(h)
    delta = grade[:, None] - grade[None, :]
    off = delta != 0
    for n in range(1, ORDER+1):
        o = exp(s)
        rhs = mul(adj(o), mul(h, o))[n]
        s[n, off] = -rhs[off]/delta[off]
    o = exp(s)
    eff = mul(adj(o), mul(h, o))
    np.testing.assert_allclose(eff[:, off], 0, atol=1e-13)
    np.testing.assert_allclose(mul(adj(o), o), constant(np.eye(len(grade))), atol=1e-13)
    columns = [(1 << a) + (1 << b) for a, b in PAIRS]
    vacuum = o[:, :, :1]
    pairs = o[:, :, columns]
    block = eff[:, columns][:, :, columns] - eff[:, :1, :1]*np.eye(len(columns))
    amplitude = mul(adj(pairs), q @ vacuum)
    # Recover the PCAT gauge from the physical multiblock eigenframe.
    lower = [0] + [1 << i for i in range(N)]
    ll = o[:, lower][:, :, lower]
    rhs = pairs[:, lower].copy()
    for n in range(1, ORDER+1):
        rhs[n] -= sum(ll[i] @ rhs[n-i] for i in range(1, n+1))
    pivot = pairs[:, columns] - mul(o[:, columns][:, :, lower], rhs)
    gram = mul(pivot, adj(pivot))
    gram[0] -= np.eye(len(columns))
    # B^dagger (B B^dagger)^(-1/2) is the within-block rotation.
    from math import comb
    invsqrt = power_series(gram, (comb(2*k, k)/(-4)**k for k in range(1, ORDER+1)))
    u = mul(adj(pivot), invsqrt)
    np.testing.assert_allclose(mul(adj(u), u), constant(np.eye(len(columns))), atol=1e-13)
    return block, amplitude, u


def production():
    bonds = [{"a": a, "b": b, "delta": [0], "J": [[xx, 0, xz], [0, 0, 0], [zx, 0, zz]]}
             for a, b, xx, xz, zx, zz in BONDS]
    cfg = {"model": {"dimension": 1, "sites": [{} for _ in range(N)],
                     "field": [0, 0, 1], "bonds": bonds},
           "expansion": {"kind": "high_field", "two_particle": True, "order": ORDER,
                         "momenta": []},
           "dynamics": {"probes": [{"kind": "spin", "direction": [.3, 0, .8],
                                    "weights": WEIGHTS}]}}
    r = glc.run(cfg)
    h = np.zeros((ORDER+1, N, N), complex)
    for e in r["hopping"]:
        h[:, e["a"], e["b"]] = [complex(*v) for v in e["coefficients"]]
    block = np.zeros((ORDER+1, len(PAIRS), len(PAIRS)), complex)
    f = np.zeros((ORDER+1, len(PAIRS), 1), complex)
    for i, a in enumerate(PAIRS):
        for j, b in enumerate(PAIRS):
            for t in set(a) & set(b):
                block[:, i, j] += h[:, sum(a)-t, sum(b)-t]
    for (a, b, _), values in r.two_particle.interaction.items():
        block[:, PAIRS.index(a[:2]), PAIRS.index(b[:2])] += values
    for (a, _, _), values in r.two_particle.transitions[0].items():
        f[:, PAIRS.index(a[:2]), 0] += values
    return block, f


def check():
    old, f, u = multiblock()
    new, g = production()
    error = lambda a, b: float(np.max(abs(a-b)))
    moments = []
    x, y = f, g
    for n in range(4):
        moments.append(error(mul(adj(f), x), mul(adj(g), y)))
        x, y = mul(old, x), mul(new, y)
    results = dict(order=ORDER, raw_hamiltonian_difference=error(old, new),
                   raw_amplitude_difference=error(f, g),
                   rotated_hamiltonian_error=error(mul(adj(u), mul(old, u)), new),
                   rotated_amplitude_error=error(mul(adj(u), f), g),
                   spectral_moment_errors=moments)
    if (results["raw_hamiltonian_difference"] < 1e-7 or
            max(results["rotated_hamiltonian_error"], results["rotated_amplitude_error"],
                *moments) > 1e-11):
        raise AssertionError(results)
    return results


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
