#pragma once
#include "glc/model.hpp"
#include <functional>
#include <stdexcept>
#include <vector>

namespace glc {
// H0 of an Ising expansion is a classical energy. Compare the reference with
// every pattern that repeats with the unit cell. A lower one proves that the
// reference is not the ground state of H0. Ties are allowed. Passing is not a
// proof: a lower pattern can need a larger cell.
template <class T>
void check_ising_reference(const std::vector<int> &levels, const std::vector<int> &reference,
                           const std::function<T(const std::vector<int> &)> &energy, T tolerance) {
    constexpr std::size_t limit = 1 << 16;
    const T bound = energy(reference) - tolerance;
    auto test = [&](const std::vector<int> &s) {
        T e = energy(s);
        if (e < bound)
            throw std::invalid_argument(
                "unstable Ising reference: the given axes are not the ground state of H0. Another "
                "spin pattern in the same unit cell has lower energy. Choose other axes");
        return e;
    };
    std::size_t total = 1;
    for (int d : levels)
        total = total > limit ? total : total * d;
    const int n = int(levels.size());
    if (total <= limit) {
        std::vector<int> s(n, 0);
        for (int i = 0; i < n;) {
            test(s);
            for (i = 0; i < n && ++s[i] == levels[i]; ++i)
                s[i] = 0;
        }
        return;
    }
    // Large cells: reverse every spin, then relax one site at a time.
    auto s = reference;
    for (int i = 0; i < n; ++i)
        s[i] = levels[i] - 1 - s[i];
    T best = test(s);
    for (bool moved = true; moved;) {
        moved = false;
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < levels[i]; ++k) {
                auto t = s;
                t[i] = k;
                T e = test(t);
                if (e < best - tolerance) {
                    best = e;
                    s = t;
                    moved = true;
                }
            }
    }
}
void check_ising_reference(const Model &, const Reference &);
} // namespace glc
