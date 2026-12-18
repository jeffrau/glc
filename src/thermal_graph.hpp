#pragma once
#include "colored_graph.hpp"
#include "glc/clusters.hpp"

namespace glc {
// A thermal interaction cluster contains selected onsite and bond terms.
// Colors retain every selected H and Q matrix, the onsite-term presence, local
// dimensions and directed endpoint order. Thus a graph isomorphism preserves
// the full family of subset Hamiltonians, not merely their summed operator.
// Its reduced log Z and source derivatives can be reused before assembly.
class ThermalGraphModel {
    const Prepared &p_;
    std::map<KernelKey, int> colors_;
    std::vector<int> bare_, onsite_, forward_, reverse_;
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
    explicit ThermalGraphModel(const Prepared &p,
                               const std::vector<std::map<std::size_t, Matrix>> *channels = nullptr)
        : p_(p) {
        for (const auto &atom : p.model->atoms)
            bare_.push_back(color({0, Real(atom.twice_spin + 1)}));
        for (const auto &term : p.terms) {
            const int da = p.model->atoms[term.sites[0].basis].twice_spin + 1;
            auto append_sources = [&](KernelKey &key, int db = 0) {
                auto append = [&](const Matrix &q) {
                    if (db)
                        append_matrix(key, reverse(q, da, db));
                    else
                        append_matrix(key, q);
                };
                if (!channels)
                    return append(term.q);
                for (auto &[index, q] : channels->at(onsite_.size())) {
                    key.push_back(index);
                    append(q);
                }
            };
            if (term.sites.size() == 1) {
                KernelKey key{1, Real(da)};
                append_matrix(key, term.h);
                append_sources(key);
                onsite_.push_back(color(std::move(key)));
                forward_.push_back(0);
                reverse_.push_back(0);
            } else {
                const int db = p.model->atoms[term.sites[1].basis].twice_spin + 1;
                KernelKey key{2, Real(da), Real(db)}, reversed{2, Real(db), Real(da)};
                append_matrix(key, term.h);
                append_sources(key);
                append_matrix(reversed, reverse(term.h, da, db));
                append_sources(reversed, db);
                onsite_.push_back(0);
                forward_.push_back(color(std::move(key)));
                reverse_.push_back(color(std::move(reversed)));
            }
        }
    }
    KernelKey operator()(const Cluster &cluster, const std::vector<Site> &sites,
                         std::size_t markers = 0) const {
        const int n = sites.size() + markers;
        Graph graph{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), {}};
        for (const auto &site : sites)
            graph.vertices.push_back(bare_[site.basis]);
        for (std::size_t k = 0; k < cluster.size(); ++k) {
            const auto &instance = cluster[k];
            const auto &term = p_.terms[instance.term];
            auto index = [&](Site site) {
                site.cell = site.cell + instance.origin;
                return int(std::lower_bound(sites.begin(), sites.end(), site) - sites.begin());
            };
            if (k >= cluster.size() - markers) {
                // Ordered operator insertions can coincide with H or each other.
                // Separate, uniquely colored vertices retain their identity and
                // leg order without overwriting any interaction edge.
                int v = int(graph.vertices.size());
                graph.vertices.push_back(-1 - 2 * instance.term - int(k + markers - cluster.size()));
                for (int i = 0; i < int(term.sites.size()); ++i) {
                    int u = index(term.sites[i]);
                    graph.edges[v][u] = graph.edges[u][v] = -1 - i;
                }
                continue;
            }
            int a = index(term.sites[0]);
            if (term.sites.size() == 1)
                graph.vertices[a] = onsite_[instance.term];
            else {
                int b = index(term.sites[1]);
                graph.edges[a][b] = forward_[instance.term];
                graph.edges[b][a] = reverse_[instance.term];
            }
        }
        auto canonical = canonical_graph(graph);
        return KernelKey(canonical.key.begin(), canonical.key.end());
    }
};
} // namespace glc
