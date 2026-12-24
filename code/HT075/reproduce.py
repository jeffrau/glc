"""Raw even spin-pair moments on the infinite chain."""
import json
import glc

model = glc.model()
model.add_spin(0.5)
model.add_exchange(glc.neighbours(model.cell), -2)
calc = glc.frequency_moments(model, order=16)
calc.add_observable("z", glc.spin([0, 0, 2]))  # Pauli normalization
result = calc.run(threads=1)
data = []
for j in range(9):
    data.append(result.frequency_correlation("z", delta=[j]).real[::2])  # Hermitian spin correlations

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
