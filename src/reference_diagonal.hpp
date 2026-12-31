#pragma once
#include "product_layout.hpp"

namespace glc {
// Costs for the complete frozen-boundary H0. The rectangle certificate is
// static only. Site graphs need a separate bound on excitation denominators.
struct ReferenceDiagonal {
    struct Term {
        int a, b, da;
        std::vector<Real> cost;
    };
    std::vector<Term> terms;
    bool certified = false;
    Real lower_bound = 0, upper_bound = 0;
    template <class Layout>
    ReferenceDiagonal(const Prepared &, const Layout &);
    template <class Layout, class Id>
    std::vector<Real> values(const Layout &, const std::vector<Id> &states) const;
    // For independent spin fields or sign-certified Ising references with
    // omitted levels, the largest physical 2S bounds the full multiplet.
    template <class Layout>
    bool certifies_sites(const Layout &, bool excitations, int full_twice_spin = 0) const;
};
// Sorted active sites, without constructing product indices. A repeated
// frozen site denotes a double occupation. Costs are relative to the
// active vacuum at the specified exterior configuration.
std::vector<ReferenceDiagonal::Term> reference_terms(const Prepared &,
                                                     const std::vector<Site> &sites,
                                                     const std::vector<Site> &frozen = {});
} // namespace glc
