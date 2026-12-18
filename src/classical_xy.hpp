#pragma once
#include "classical_model.hpp"

namespace glc::classical {

// In the local planes a scalar bond depends only on theta_a - theta_b.
// Check the projected Hamiltonian AND every source exactly, without assuming
// that equal ambient exchanges imply equal exchanges in the two local frames.
template <class T> bool xy_eligible(const PreparedSpins<T> &m) {
    if (m.links.empty())
        return false;
    for (const auto &s : m.sites) {
        if (s.n != 2)
            return false;
        for (const auto &f : s.terms)
            for (const auto &[p, v] : f)
                if (p != Powers{0, 0} && p != Powers{1, 0} && p != Powers{0, 1})
                    return false;
    }
    for (const auto &b : m.links)
        for (const auto &f : b.terms) {
            if (f.empty())
                continue;
            auto x = f.find({1, 0, 1, 0}), y = f.find({0, 1, 0, 1});
            if (f.size() != 2 || x == f.end() || y == f.end() || x->second != y->second)
                return false;
        }
    return true;
}

// A Fourier monomial is i^p exp(i m theta), with p=0 or 1. On a bond
// theta is the angle difference. For a site it is the local spin angle.
// Keep the real and imaginary coefficients in the original scalar ring,
// so the same calculation works over the rationals.
template <class T>
Table<T> xy_factor(const Channels<T> &terms, bool bond, const SeriesRing<T> &r, Space &space,
                   std::vector<Row<T>> &logs) {
    Channels<T> f(terms.size());
    for (std::size_t i = 0; i < terms.size(); ++i)
        for (const auto &[p, value] : terms[i]) {
            // The xx coefficient alone multiplies cos(theta_a - theta_b).
            if (bond ? !p[0] : !nonzero(p))
                continue;
            bool sine = !bond && p[1];
            f[i][{1, sine}] = sine ? T(-value / 2) : T(value / 2);
            f[i][{0u - 1, sine}] = value / 2;
        }
    auto table = exponential<true>(f, Powers(2), r, space);
    // For a real exponent the constant harmonic is real. Pull its log
    // outside the linked subtraction once per site/bond in the unit cell.
    table.erase({0, 1});
    auto &constant = table.at({0, 0});
    auto log = r.function(constant, true);
    if (!bond)
        for (std::size_t i = 0; i < terms.size(); ++i)
            if (auto it = terms[i].find({0, 0}); it != terms[i].end())
                log[r.width + i] += it->second;
    space.keep(1, storage(log), "XY normalization");
    logs.push_back(std::move(log));
    auto inverse = r.function(constant, false);
    constant = r.one();
    for (auto &[k, row] : table)
        if (k[0]) {
            auto ratio = r.multiply(row, inverse);
            if (storage(ratio) > storage(row))
                space.keep(1, storage(ratio) - storage(row), "XY harmonic");
            row = std::move(ratio);
        }
    std::erase_if(table, [](const auto &entry) { return !nonzero(entry.second); });
    return table;
}

} // namespace glc::classical
