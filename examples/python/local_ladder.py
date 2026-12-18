"""Three triplet branches and spin interference on a frustrated ladder."""
import glc


def ladder(y=0.4):
    cell = glc.unit_cell([1])
    a, b = cell.add_site([0, -.25]), cell.add_site([0, .25])
    m = glc.model(cell, spin=0.5, name="Strong rungs")
    m.add_exchange(a, b, [0], 1)
    for i, j, coupling in [(a, a, 1), (b, b, 1), (a, b, y), (b, a, y)]:
        m.add_exchange(i, j, [1], coupling)
    return m


if __name__ == "__main__":
    m = ladder()
    calc = glc.local_product(m, order=4, blocks=[m.cell.sites], block_origins=[[0, 0]])
    calc.add_excitations(levels="lowest_multiplet", momenta=[[0, 0], [0.5, 1]])
    calc.add_dynamical_structure_factor({"sz": glc.spin([0, 0, 1])})
    result = calc.run()
    print("Energy per physical spin", result.series("energy_per_site").coefficients)
    print("Triplet energies at pi, lambda=0.2", result.spectrum([[0.5]], at=0.2)[0]["energies"])
    for point in result["dynamics"]["momenta"]:
        print("q", point["q"], "one-triplet Sz weight", point["probes"][0]["total_weight_series"]["coefficients"])
