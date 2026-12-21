"""Coupled spin spectrum for the [111] field scan of McClarty et al. (2018).

The FM point is Fig. 5 in the published supplement. See
docs/python/coupled-kitaev.md for the normalization, controls and plots.
"""

import glc


def calculation(order, k=-1, shift=1):
    """Use the packaged honeycomb cell. Its bonds carry one unit of exchange."""
    cfg = glc.load_example("kitaev_111")["model"]
    # Native examples store basis sites in fractional coordinates.
    cell = glc.unit_cell(*(r[:2] for r in cfg["lattice"][:2]), coordinates="fractional")
    sites = [cell.add_site(row["position"][:2]) for row in cfg["sites"]]
    axis = cfg["field"]
    # At u=1/(h+shift), multiply energies by h+shift. The interpolating
    # field is 1-shift*u, giving exactly h in physical units.
    m = glc.model(cell, spin=0.5, field=[(1 - shift) * x for x in axis])
    for b in cfg["bonds"]:
        bond = cell.bond(sites[b["a"]], sites[b["b"]], b["delta"][:2])
        m.add_exchange(bond, [[2*k*j for j in row] for row in b["J"]])
    calc = glc.high_field(m, order=order, reference_fields=[axis, axis] if shift else None)
    calc.add_dynamical_structure_factor(glc.cartesian_spins(prefix=""))
    return calc


if __name__ == "__main__":
    cutoff = 6
    result = glc.experimental.coupled(calculation(order=6), threads=1)
    print("Halfway from Gamma' to M, order", result.order, "radius", cutoff)
    print("    h    lowest    pair edge    strongest energy above lowest    weight")
    for h in [3, 2, 1.5, 1]:
        scale = h + 1
        point, = result.spectrum([[.75, .75]], cutoff=cutoff, at=1/scale)
        lowest, *rest = point["response"]["groups"]

        def intensity(group):
            return sum(group["tensor"][i][i][0] for i in range(3))

        bright = max(rest, key=intensity)
        print(f"{h:5.2f}  {scale*lowest['energy']:8.4f}  {scale*point['continuum'][0][0]:11.4f}"
              f"  {scale*bright['energy']:31.4f}  {intensity(bright):8.4f}")
