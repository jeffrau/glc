"""Spin-half square Néel antiferromagnet, longitudinal poles about the Ising limit."""
import glc


def configuration(order=4, momenta=None):
    c = glc.load_example("neel_square")
    # Magnetic reciprocal coordinates for (0,0), (pi,0), (pi/2,pi/2), (pi,pi).
    points = [[0, 0], [.5, .5], [.5, 0], [1, 0]] if momenta is None else momenta
    c["expansion"] = dict(kind="ising", reference_axes=[[0, 0, 1], [0, 0, -1]],
                          algorithm="clusters", order=order, momenta=points,
                          isolated_pair={"bare_energy": 3})
    c["dynamics"] = dict(probes=[dict(name="Sz", kind="spin", direction=[0, 0, 1])])
    # The fourth-order calculation fits under this limit with compact states.
    c["limits"] = dict(max_states=64 if order <= 4 else 4096, max_clusters=500000)
    c["symmetry"] = dict(enabled=glc.has_spglib)
    return c


if __name__ == "__main__":
    r = glc.run(configuration(), threads=4 if glc.has_openmp else 1)
    for p in r["isolated_pair"]["momenta"]:
        print("q", p["q"], "summed weight", r.series(p["weight_series_keys"][0]).coefficients)
        for pole in p["poles"]:
            print(pole["multiplicity"], "x", pole["energy"])
