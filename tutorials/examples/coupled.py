"""One excitation coupled to an adjacent pair on a chain. See docs/python/experimental.md."""

import glc


def chain(order, g=0.05):
    """H0 counts excitations. Hopping is 0.2 and each conversion vertex is g/2."""
    m = glc.model()
    n = [[0, 0], [0, 1]]
    x = [[0, 1], [1, 0]]
    up = [[0, 1], [0, 0]]
    down = [[0, 0], [1, 0]]
    a = m.add_local(n, {"n": n, "x": x, "up": up, "down": down}, physical_spins=1)
    bond = m.cell.bond(a, a, [1])
    m.add_product(bond, "up", "down", 0.2)
    m.add_product(bond, "down", "up", 0.2)
    m.add_product(bond, "n", "x", g / 2)
    m.add_product(bond, "x", "n", g / 2)

    calc = glc.local_product(m, order=order)
    calc.add_dynamical_structure_factor({"x": glc.operator(a, "x"),
                                         "pair": glc.product(bond, "x", "x")})
    return calc


def main():
    result = glc.experimental.coupled(chain(order=8), threads=4 if glc.has_openmp else 1)
    cutoff = 128
    eta = 0.02
    pair = (0, 0, (1, 0, 0))
    print("Adjacent conversion coefficients", result.conversion.get((pair, 0, (0, 0, 0))))
    omega = [1.3 + i / 2000 for i in range(401)]
    point, = result.spectrum([[0]], cutoff=cutoff, frequencies=omega, eta=eta)
    response = point["response"]
    intensity = [a[0][0][0] for a in response["structure_factor"]]
    print("Order", result.order, "at q=0, radius", point["cutoff"], "eta", eta)
    print("Pair continuum estimate", point["continuum"])
    print("Peak grid energy", omega[intensity.index(max(intensity))])
    print("Sum rule residual", response["sum_rule_residual"])
    # plot(omega, intensity, result.order, cutoff, eta)


def plot(omega, intensity, order, cutoff, eta):
    import math
    import matplotlib.pyplot as plt

    plt.style.use("scripts/default.mplstyle")
    fig, ax = plt.subplots(figsize=(4.8, 3.45))
    # With g=0 this source excites one exact pole at 1+2t.
    free = [eta / (math.pi * ((w - 1.4)**2 + eta**2)) for w in omega]
    ax.plot(omega, free, "--", color="0.4", label=r"$g=0$")
    ax.plot(omega, intensity, label=r"$g=0.05$")
    ax.set(xlabel=r"Energy $\omega$", ylabel=r"$S^{xx}(0,\omega)$",
           title=rf"Order {order}, $q=0$, $R={cutoff}$, $\eta={eta:g}$",
           xlim=(1.34, 1.46), ylim=(0, None))
    ax.legend()
    fig.savefig("spectrum.png", dpi=220)


if __name__ == "__main__":
    main()
