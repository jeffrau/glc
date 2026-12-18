"""Energy and residue of a pair pole with nonconserving anisotropic exchange."""
from fractions import Fraction
import glc


def main():
    cfg = {
        "model": {
            "dimension": 1, "field": [0, 0, 2],
            "sites": [{"spin": Fraction(1, 2)}],
            "bonds": [{"a": 0, "b": 0, "delta": [1],
                       "J": [[-.55, .08, .15], [-.07, -.15, .11], [.13, -.12, -1.]]}],
        },
        "expansion": {"kind": "high_field", "order": 6, "two_particle": True, "momenta": []},
        "dynamics": {"probes": [
            {"kind": "bond", "name": "Q", "bond_indices": [0],
             "tensor": [[1, 0, 0], [0, -1, 0], [0, 0, 0]]}]},
    }
    result = glc.run(cfg)
    momenta = [[0], [.173], [.5]]
    for point in result.pair_bound_series(momenta, mesh=64):
        print("q", point["q"], point["status"], "radii", point["cutoff_history"])
        for shell in point["shells"]:
            for pole in shell["poles"]:
                print(pole["status"], "energy", pole["energy"])
                print("weight through", pole["tensor_order"],
                      [t[0][0][0] for t in pole["tensor"]])
            for candidate in shell["rejected"]:
                print("unresolved", candidate["reason"])


if __name__ == "__main__":
    main()
