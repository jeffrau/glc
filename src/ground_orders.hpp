
#pragma once
#include <cstddef>
namespace glc {
// Projection in intermediate normalization. A policy can supply a reusable
// workspace by reference, or a fresh Eigen vector by value. Any scaling
// must agree on the projected energy and on each convolution term.
template <class States, class Energies, class Apply, class Energy, class Subtract, class Resolve>
void ground_orders(States &psi, Energies &energy, Apply apply, Energy project, Subtract subtract,
                   Resolve resolve) {
    psi[0][0] = 1;
    for (std::size_t n = 1; n < psi.size(); ++n) {
        decltype(auto) rhs = apply(psi[n - 1]);
        energy[n] = project(rhs[0]);
        for (std::size_t k = 1; k < n; ++k)
            subtract(rhs, energy[k], psi[n - k]);
        resolve(n, rhs, psi[n]);
    }
}
} // namespace glc
