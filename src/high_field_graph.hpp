#pragma once
#include "colored_graph.hpp"
#include "glc/clusters.hpp"

namespace glc {
// High-field finite kernels have only onsite H0; no external Ising boundary.
// Vertex colors retain the complete onsite reference and local observable.
// Directed edge colors retain each selected perturbing bond. A vertex
// permutation preserves the vacuum and therefore its energy/expectation series.
// Bond observables are excluded: their unselected and boundary bonds would
// require additional graph colors. The original matrix cache handles them.
class HighFieldGraphModel {
    const Prepared &p_;
    std::map<KernelKey, int> colors_;
    std::vector<int> vertices_, forward_, reverse_;
    int color(KernelKey key) {
        auto [it, added] = colors_.emplace(std::move(key), colors_.size() + 1);
        return it->second;
    }
    static Matrix reverse(const Matrix &a, int da, int db) {
        Matrix out(a.rows(), a.cols());
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < a.cols(); ++j)
                out(i / da + db * (i % da), j / da + db * (j % da)) = a(i, j);
        return out;
    }

  public:
    static bool eligible(const Prepared &p) {
        if (p.ising)
            return false;
        for (const auto &q : p.q_bonds)
            if (q.norm() != 0)
                return false;
        for (const auto &term : p.terms)
            if (term.sites.size() != 2)
                return false;
        return true;
    }
    explicit HighFieldGraphModel(const Prepared &p) : p_(p) {
        if (!eligible(p))
            throw std::invalid_argument(
                "high-field graph cache requires onsite references and probes");
        for (std::size_t a = 0; a < p.model->atoms.size(); ++a) {
            KernelKey key{0, Real(p.model->atoms[a].twice_spin + 1)};
            append_matrix(key, p.onsite[a]);
            append_matrix(key, p.q_onsite[a]);
            vertices_.push_back(color(std::move(key)));
        }
        for (const auto &term : p.terms) {
            const int da = p.model->atoms[term.sites[0].basis].twice_spin + 1;
            const int db = p.model->atoms[term.sites[1].basis].twice_spin + 1;
            KernelKey key{1, Real(da), Real(db)}, reversed{1, Real(db), Real(da)};
            append_matrix(key, term.h);
            append_matrix(reversed, reverse(term.h, da, db));
            forward_.push_back(color(std::move(key)));
            reverse_.push_back(color(std::move(reversed)));
        }
    }
    KernelKey operator()(const Cluster &cluster, const std::vector<Site> &sites) const {
        const int n = sites.size();
        Graph graph{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), {}};
        for (const auto &site : sites)
            graph.vertices.push_back(vertices_[site.basis]);
        for (const auto &instance : cluster) {
            const auto &term = p_.terms[instance.term];
            auto index = [&](Site site) {
                site.cell = site.cell + instance.origin;
                return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
            };
            const int a = index(term.sites[0]), b = index(term.sites[1]);
            if (graph.edges[a][b])
                throw std::logic_error("duplicate high-field graph edge");
            graph.edges[a][b] = forward_[instance.term];
            graph.edges[b][a] = reverse_[instance.term];
        }
        auto canonical = canonical_graph(graph);
        KernelKey key{-4}; // Distinct from the finite-matrix cache's nonnegative dimension.
        key.insert(key.end(), canonical.key.begin(), canonical.key.end());
        return key;
    }
};
} // namespace glc
