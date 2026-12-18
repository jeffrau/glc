"""Full ordered real-space correlations in the antiferromagnetic XXZ chain."""
import glc


def xxz(order=6, *, pairs=None, transverse=False):
    # The Ising split keeps Jzz=1 and multiplies Jxx=Jyy=1 by lambda.
    j = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    direction = [1, 0, 0] if transverse else [0, 0, 1]
    if pairs is None:
        pairs = [dict(a=0, b=0, delta=[2])]
    return dict(
        model=dict(name="XXZ chain", dimension=1, lattice=[[1, 0, 0], [0, 2, 0], [0, 0, 3]],
                   sites=[dict(position=[0]), dict(position=[.5])],
                   bonds=[dict(a=0, b=1, delta=[d], J=j) for d in (0, -1)]),
        expansion=dict(kind="ising", algorithm="sites", order=order,
                       reference_axes=[[0, 0, 1], [0, 0, -1]]),
        static_structure=dict(probes=[dict(kind="spin", direction=direction)], pairs=pairs),
        symmetry=dict(enabled=glc.has_spglib),
        limits=dict(max_states=1 << max(18, order + int(transverse)), threads=2 if glc.has_openmp else 1))


if __name__ == "__main__":
    r = glc.run(xxz())
    print("4 <Sz(0) Sz(4)>", [4*c.real for c in r.correlation(0, 0, [2])])
    print("4 <Sz(0) Sz(7)>", [4*c.real for c in r.correlation(0, 1, [3])])
    print("Finite static solves", r["static_calculation"]["finite_solves"])
    x = glc.run(xxz(transverse=True))
    print("4 <Sx(0) Sx(4)>", [4*c.real for c in x.correlation(0, 0, [2])])
