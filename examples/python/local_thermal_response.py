"""Uniform and rung-staggered responses on a frustrated spin-half ladder."""
import glc
from local_ladder import ladder

if __name__ == "__main__":
    calc = glc.high_temperature(ladder(), order=4, backend="local")
    for i, axis in enumerate("xyz"):
        direction = [int(j == i) for j in range(3)]
        calc.add_observable({
            "M" + axis: glc.moment(direction),
            "L" + axis: glc.moment(direction, weights=[1, -1]),
        })
    result = calc.run()
    print("log Z order", result.log_partition(per="cell").order)
    for pair in [("Mz", "Mz"), ("Lz", "Lz"), ("Mz", "Lz")]:
        series = result.susceptibility(*pair, per="site")
        print(*pair, "susceptibility per spin through order", series.order, series.coefficients)
