"""One- and two-particle dynamical structure factors in a [111] field."""
import glc


def calculation(symmetry=True):
    cfg = glc.load_example("kitaev_111_dynamics")
    cfg["symmetry"] = dict(enabled=symmetry, action="signed_permutations",
                           antiunitary=True, probes="covariant")
    cfg["limits"]["max_states"] = 4096
    cfg["expansion"].update(order=4, two_particle=True, evaluate_at=.2,
                            momenta=[[.5, 0]])
    return glc.run(cfg)


if __name__ == "__main__":
    result = calculation()
    print("Reused supports", result["symmetry"]["passes"]["pair"]["clusters_reused"])
    one = result.spectrum([[.5, 0]], at=.2)[0]
    for group in one["degenerate_groups"]:
        print("One-particle pole", group["bands"], "zz weight", group["summed_tensor"][2][2][0])
    grid = [1.65, 1.75, 1.85, 1.95]
    two = result.pair_spectrum([[.5, 0]], at=.2, cutoff=5, mesh=32,
                               frequencies=grid, eta=.02)[0]["response"]
    for w, tensor in zip(grid, two["structure_factor"]):
        print("Two-particle response", w, tensor[2][2][0])
