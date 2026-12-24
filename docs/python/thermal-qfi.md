# Quantum Fisher information of the Heisenberg chain

[Python guide](../python-interface.md) · [Quantum Fisher information](frequency-moments.md#quantum-fisher-information) · [Extrapolation](extrapolation.md)

How many spins must be entangled to explain a neutron scattering
spectrum? A strong antiferromagnetic peak can arise from thermal
correlations alone. By weighting the magnetic response at each energy
transfer, we can extract the [quantum Fisher information](https://doi.org/10.1038/nphys3700)
(QFI) and put a lower bound on the **entanglement depth**.

For spin-$1/2$, a QFI per spin $f_Q>1$ witnesses entanglement.
If $f_Q>2$, even a collection of entangled pairs cannot account for
the signal. At least three spins must be entangled together.
Falling below a threshold leaves the question open.

In KCuF$_3$ the neutron estimate at the antiferromagnetic wave vector
rises from about 0.91 at 200 K to 1.17 at 150 K. Can a high-temperature
expansion of the Heisenberg chain follow the first crossing? How far
can we trust it as the chain cools?

![Two order-16 Padé curves compared with matrix product state results on the chain and with KCuF3 neutron and broadened DMRG data](figures/thermal-qfi.png)

*The curves show two Padé approximants to the same order-16 series.
The dotted line marks $f_Q=1$. Left, matrix product state (MPS) results
for the isolated chain from [Menon et al., Fig. 2](https://arxiv.org/pdf/2212.05372v2#page=7).
Right, neutron measurements and DMRG including instrumental resolution
from [Laurell et al., Fig. 7(f)](https://arxiv.org/pdf/2405.10899v1#page=20).*

Both curves cross 1 near $k_BT/J=0.55$, or 214 K for the exchange
$J=33.5$ meV used by [Scheie et al.](https://arxiv.org/pdf/2102.08376#page=2)
in their analysis of KCuF$_3$.
At 200 K the isolated chain gives about 1.08, while the broadened
DMRG result is 0.96, on the same side of the threshold as the
neutron data. The series describes the isolated chain without
instrumental broadening or coupling between chains.

## Calculate the QFI

Use a spin-$1/2$ Heisenberg chain with nearest-neighbor exchange $J=1$
and zero field. GLC computes the QFI directly. Use `momentum=[0.5]`
to select the same $q=\pi$ as the data. By isotropy the single
$z$ component per spin equals the [normalized QFI](https://doi.org/10.1103/PhysRevB.107.059902)
obtained by averaging the three components. At zero momentum the
total $S^z$ is conserved, so the QFI vanishes.

We want to know whether adding another order changes the entanglement
bound. A single run through order 16 lets us compare the last three
orders at the temperatures of the MPS data.

With $x=\beta J$ the series starts at $x^2/2$. We fit $f_Q/x^2$ and
multiply by $x^2$ when evaluating the result. A $[L/M]$ fit then uses
the original series through order $N=L+M+2$.

```python
import glc

chain = glc.model()
a = chain.add_spin(0.5)
chain.add_exchange(a, a, [1], 1)

calc = glc.high_temperature(chain, order=16, algorithm="abstract_graphs")
calc.add_quantum_fisher_information({"z": glc.spin("z")})
r = calc.run(threads=1)
r.save("thermal-qfi.json")

f = r.qfi("z", momentum=[0.5])
assert max(map(abs, r.qfi("z").coefficients)) < 1e-13

reduced = f.shifted(-2)
for x in (2, 3, 4):
    table = reduced.pade_table(at=x, max_degree=8)
    for row in table["approximants"]:
        L, M = row["m"], row["n"]
        N = L + M + 2
        if N >= 14 and row.get("eligible"):
            print(x, N, f"[{L}/{M}]", f"{x**2 * row['value']:.3f}")
```

`pade_table` builds and screens the fits at each temperature.
For example, the order-16 $[7/7]$ fit has a pole at $k_BT/J=2.919$
on cooling from high temperature. GLC flags it as ineligible at all
three temperatures, leaving $[6/8]$ and $[8/6]$ at that order.

## Can we resolve the next threshold?

![Taylor sums separate as the temperature falls, while the Padé curves stay together longer and then split across the threshold of two](figures/thermal-qfi-orders.png)

*Left, Taylor sums through order $N$. Right, the even orders 14 and 16
and both fits at the intervening odd order 15. The dotted line marks
the threshold for three-spin entanglement.*

At $k_BT/J=1/2$ the even-order Taylor sums alternate in sign. All five
Padé estimates are close to 1.1, in good agreement with the MPS
result. At $1/4$ the answer depends on the order.

| Order $N$ | Padé $[L/M]$ | $k_BT/J=1/2$ | $1/3$ | $1/4$ |
|---:|---:|---:|---:|---:|
| 14 | [6/6] | 1.122 | 1.671 | 2.187 |
| 15 | [6/7] | 1.117 | 1.627 | 2.050 |
| 15 | [7/6] | 1.117 | 1.620 | 2.021 |
| 16 | [6/8] | 1.108 | 1.528 | 1.727 |
| 16 | [8/6] | 1.107 | 1.486 | 1.449 |
| MPS | — | 1.12 | 1.59 | 1.92 |

All five fits cross $f_Q=1$ between $k_BT/J=0.551$ and $0.555$.
At $k_BT/J=1/4$, orders 14 and 15 put $f_Q$ above 2. Both order-16
fits fall below 2 and disagree with each other by 0.28. At this
lower temperature the series alone cannot establish three-spin
entanglement.

The [Python example](../../examples/python/thermal_qfi.py) saves
`thermal-qfi.json`. From the repository root, the Matplotlib script
[`docs/python/figures/plot_qfi.py`](figures/plot_qfi.py) reads that
file and the [points digitized from the published figures](data/thermal-qfi.csv).
`half_bar` gives half the height of each plotted error bar.
