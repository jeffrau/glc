"""Triangular Heisenberg antiferromagnet with tilted 120-degree order."""
from fractions import Fraction
import math

import glc
import numpy as np


def frame():
    # A generic spatial orientation avoids accidental signed-axis permutations.
    u = np.array([1., 2., 3.])
    u /= np.linalg.norm(u)
    n = np.array([4., 1., -2.])
    n /= np.linalg.norm(n)
    return np.column_stack((u, np.cross(n, u), n))


def triangular(order=3, *, orientation=None):
    h = math.sqrt(3)
    lattice = [[1.5, h/2, 0], [0, h, 0], [0, 0, 4]]
    sites = [dict(position=[i/3, i/3, 0], spin=Fraction(1, 2)) for i in range(3)]
    bonds = []
    for i in range(3):
        # Every directed neighbor advances the sublattice by one.
        wrap = int(i == 2)
        for x, y in [(0, 0), (0, -1), (-1, 0)]:
            bonds.append(dict(a=i, b=(i+1) % 3, delta=[x+wrap, y+wrap, 0],
                              J=np.eye(3).tolist()))
    angles = 2*np.pi*np.arange(3)/3
    r = frame() if orientation is None else orientation
    axes = np.column_stack((np.cos(angles), np.sin(angles))) @ r[:, :2].T
    probes = [dict(kind="spin", name="S"+k, direction=d.tolist())
              for k, d in zip("xyz", np.eye(3))]
    return dict(model=dict(dimension=2, lattice=lattice, sites=sites, bonds=bonds),
                expansion=dict(kind="ising", reference_axes=axes.tolist(), order=order,
                               excitations=True, momenta=[[.173, .219]], evaluate_at=.1),
                limits=dict(threads=1, max_states=2048), dynamics=dict(probes=probes),
                symmetry=dict(enabled=True, action="spin_space",
                              require_reduction=True))


def rotated_kitaev(*, orientation=None):
    cfg = glc.load_example("kitaev_111_dynamics")
    cfg["expansion"].update(order=4, momenta=[[.13, .21]])
    cfg["limits"].update(threads=1)
    r = frame() if orientation is None else orientation
    m = cfg["model"]
    m["field"] = cfg["observable"]["direction"] = (r @ m["field"]).tolist()
    for b in m["bonds"]:
        b["J"] = (r @ b["J"] @ r.T).tolist()
    cfg["symmetry"] = dict(enabled=True, action="spin_space", antiunitary=True)
    return cfg


def square_exchange(*, angle=.371, field=3., dm=False, order=4):
    """Tilted XXZ compass or a zero-field model with skew exchange on each bond."""
    cfg = glc.load_example("heisenberg_compass_square")
    cfg.pop("observable", None)
    cfg.pop("conventions", None)
    cfg["limits"].update(threads=1, max_states=4096)
    cfg["symmetry"] = dict(enabled=True, action="spin_space", antiunitary=True)
    r = frame()
    m = cfg["model"]
    m["name"] = "Square exchange with DM" if dm else "Tilted square XXZ compass"
    m["field"] = (r @ [0, 0, field]).tolist()
    for i, b in enumerate(m["bonds"]):
        if dm:
            x, y, z = np.eye(3)[i]
            j = np.eye(3) + .37*np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        else:
            j = np.diag([-1., -1., -.8])
            if angle is not None:
                n = np.array([np.cos(i*angle), np.sin(i*angle), 0.])
                j -= .4*np.outer(n, n)
        b["J"] = (r @ j @ r.T).tolist()
    if field:
        cfg["expansion"] = dict(kind="high_field", order=order, excitations=True,
                                momenta=[[.13, .19]], evaluate_at=.4)
        cfg["dynamics"] = dict(probes=[dict(kind="spin", name="Sx", direction=[1, 0, 0])])
    else:
        cfg["expansion"] = dict(kind="high_temperature", order=order)
    return cfg


if __name__ == "__main__":
    cfg = triangular()
    report = glc.symmetry(cfg)
    print("Inferred rotation constraints", report["spin_space"])
    print("Lattice maps", report["distinct_lattice_maps"])
    result = glc.run(cfg)
    print("Reused clusters", result["symmetry"]["clusters_reused"])
    print("Energies", result["bands"][0]["energies"])
