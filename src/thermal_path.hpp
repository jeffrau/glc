#pragma once
#include "exact_zero.hpp"
#include "glc/clusters.hpp"
#include <optional>

namespace glc {
inline Tensor thermal_exchange_cofactor(const Tensor &j) {
    Tensor result;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            result(a, b) = j((a + 1) % 3, (b + 1) % 3) * j((a + 2) % 3, (b + 2) % 3) -
                           j((a + 1) % 3, (b + 2) % 3) * j((a + 2) % 3, (b + 1) % 3);
    return result;
}

// At the first possible order, every term in a linked interaction cluster
// occurs once. A simple exchange path with source-only endpoint insertions
// then has at most two local operators at each site. Their normalized traces
// are independent of operator ordering, so the permutation factorial cancels.
// This returns the reduced log Z coefficient multiplying beta^N source^2.
inline std::optional<Series> thermal_path_series(const Prepared &p, const Cluster &cluster,
                                                 std::size_t order, bool next_order,
                                                 std::array<const Matrix *, 2> probes = {}) {
    if (cluster.size() > order || order - cluster.size() > (next_order ? 1u : 0u) ||
        cluster.size() < 3)
        return {};
    auto sites = cluster_sites(p, cluster);
    std::vector<std::vector<std::pair<int, int>>> edges(sites.size());
    std::vector<std::pair<int, int>> sources;
    std::size_t bonds = 0;
    auto index = [&](Site site, Cell origin) {
        site.cell = site.cell + origin;
        return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
    };
    for (std::size_t t = 0; t < cluster.size(); ++t) {
        const auto &instance = cluster[t];
        const auto &term = p.terms[instance.term];
        if (term.sites.size() == 1 && exact_zero(term.h)) {
            sources.emplace_back(index(term.sites[0], instance.origin), t);
        } else if (term.model_bond >= 0 && exact_zero(term.q)) {
            int a = index(term.sites[0], instance.origin);
            int b = index(term.sites[1], instance.origin);
            edges[a].emplace_back(b, t);
            edges[b].emplace_back(a, t);
            ++bonds;
        } else
            return {};
    }
    if (sources.size() != 2 || bonds + 1 != sites.size())
        return {};
    const int first = sources[0].first, last = sources[1].first;
    if (first == last)
        return {};
    for (std::size_t i = 0; i < sites.size(); ++i)
        if (edges[i].size() != std::size_t(int(i) == first || int(i) == last ? 1 : 2))
            return {};
    // Optional overrides follow the order of the two endpoint terms in the cluster.
    auto probe = [&](int which) -> const Matrix & {
        return probes[which] ? *probes[which] : p.terms[cluster[sources[which].second].term].q;
    };
    auto endpoint = [&](int which) {
        const auto site = sources[which].first;
        const Matrix &q = probe(which);
        const auto &spin = p.spins[sites[site].basis];
        Vec3 v;
        for (int mu = 0; mu < 3; ++mu)
            v[mu] = checked_real((q * spin[mu]).trace(), "path source trace") / q.rows();
        return v;
    };
    if (order > cluster.size()) {
        // The next coefficient uses local three-spin traces. General even-rank
        // probes do not obey this formula; admit exactly linear spin operators.
        for (int which = 0; which < 2; ++which) {
            const auto site = sources[which].first;
            const Matrix &q = probe(which);
            const auto &spin = p.spins[sites[site].basis];
            const Real value = Real(p.model->atoms[sites[site].basis].twice_spin) / 2;
            const Real r = value * (value + 1) / 3;
            if (r == 0)
                return {};
            const Vec3 coefficients = endpoint(which) / r;
            Matrix linear = Matrix::Zero(q.rows(), q.cols());
            for (int mu = 0; mu < 3; ++mu)
                linear += coefficients[mu] * spin[mu];
            if (!exact_zero(linear - q))
                return {};
        }
    }
    Tensor product = Tensor::Identity();
    std::vector<Tensor> tensors;
    Real factor = bonds % 2 ? -Real(1) : Real(1);
    int previous = -1, current = first;
    std::size_t traversed = 0;
    while (current != last && traversed <= bonds) {
        auto next = std::find_if(edges[current].begin(), edges[current].end(),
                                 [&](const auto &edge) { return edge.first != previous; });
        if (next == edges[current].end())
            return {};
        auto [neighbor, term_index] = *next;
        const auto &instance = cluster[term_index];
        const auto &term = p.terms[instance.term];
        const auto &tensor = p.model->bonds[term.model_bond].exchange;
        const Tensor oriented =
            index(term.sites[0], instance.origin) == current ? tensor : Tensor(tensor.transpose());
        product = (product * oriented).eval();
        tensors.push_back(oriented);
        if (neighbor != last) {
            const Real spin = Real(p.model->atoms[sites[neighbor].basis].twice_spin) / 2;
            factor *= spin * (spin + 1) / 3;
        }
        previous = current;
        current = neighbor;
        ++traversed;
    }
    if (current != last || traversed != bonds)
        return {};
    Series result(order);
    const Vec3 left = endpoint(0), right = endpoint(1);
    result.c[cluster.size()] = factor * left.dot(product * right);
    if (order > cluster.size()) {
        Real correction = 0;
        for (std::size_t repeated = 0; repeated < bonds; ++repeated) {
            Tensor contracted = Tensor::Identity();
            const Tensor cofactor = thermal_exchange_cofactor(tensors[repeated]);
            for (std::size_t edge = 0; edge < bonds; ++edge)
                contracted = (contracted * (edge == repeated ? cofactor : tensors[edge])).eval();
            correction += left.dot(contracted * right);
        }
        result.c[cluster.size() + 1] = factor * correction / 12;
    }
    return result;
}
// The source-free counterpart: a simple cycle has exactly two spin operators
// at every vertex at its first possible order. Contract the exchange tensors
// around the loop, with one normalized spin-pair trace per vertex.
inline std::optional<Series> thermal_cycle_series(const Prepared &p, const Cluster &cluster,
                                                  std::size_t order, bool next_order) {
    if (cluster.size() > order || order - cluster.size() > (next_order ? 1u : 0u) ||
        cluster.size() < 3)
        return {};
    auto sites = cluster_sites(p, cluster);
    if (sites.size() != cluster.size())
        return {};
    std::vector<std::vector<std::pair<int, int>>> edges(sites.size());
    auto index = [&](Site site, Cell origin) {
        site.cell = site.cell + origin;
        return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
    };
    for (std::size_t t = 0; t < cluster.size(); ++t) {
        const auto &instance = cluster[t];
        const auto &term = p.terms[instance.term];
        if (term.model_bond < 0 || !exact_zero(term.q))
            return {};
        int a = index(term.sites[0], instance.origin), b = index(term.sites[1], instance.origin);
        edges[a].emplace_back(b, t);
        edges[b].emplace_back(a, t);
    }
    for (const auto &row : edges)
        if (row.size() != 2)
            return {};
    Tensor product = Tensor::Identity();
    std::vector<Tensor> tensors;
    int previous = -1, current = 0;
    std::size_t traversed = 0;
    do {
        auto next = std::find_if(edges[current].begin(), edges[current].end(),
                                 [&](const auto &edge) { return edge.first != previous; });
        if (next == edges[current].end())
            return {};
        auto [neighbor, term_index] = *next;
        const auto &instance = cluster[term_index];
        const auto &term = p.terms[instance.term];
        const auto &tensor = p.model->bonds[term.model_bond].exchange;
        const Tensor oriented =
            index(term.sites[0], instance.origin) == current ? tensor : Tensor(tensor.transpose());
        product = (product * oriented).eval();
        tensors.push_back(oriented);
        previous = current;
        current = neighbor;
        ++traversed;
    } while (current != 0 && traversed < cluster.size());
    if (current != 0 || traversed != cluster.size())
        return {};
    const std::size_t length = cluster.size();
    Real factor = length % 2 ? -Real(1) : Real(1);
    for (const auto &site : sites) {
        const Real spin = Real(p.model->atoms[site.basis].twice_spin) / 2;
        factor *= spin * (spin + 1) / 3;
    }
    Series result(order);
    result.c[length] = factor * product.trace();
    if (order > length) {
        Real correction = 0;
        for (std::size_t repeated = 0; repeated < length; ++repeated) {
            const Tensor cofactor = thermal_exchange_cofactor(tensors[repeated]);
            Tensor contracted = Tensor::Identity();
            for (std::size_t edge = 0; edge < length; ++edge)
                contracted = (contracted * (edge == repeated ? cofactor : tensors[edge])).eval();
            correction += contracted.trace();
        }
        // One edge repeats. The two local three-spin traces, repeated-edge
        // factorial and ordering-sign average give 1/12 times its cofactor.
        // Cofactor, not adjugate; computing minors also handles singular J.
        result.c[length + 1] = factor * correction / 12;
    }
    return result;
}
} // namespace glc
