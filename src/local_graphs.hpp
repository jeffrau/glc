#pragma once
#include "abstract_sites.hpp"
#include "colored_graph.hpp"
#include "glc/local_system.hpp"
#include <numeric>

namespace glc::local_detail {
// Colors have meaning only in one calculation. The basis index fixes the
// local frame, all level labels, energies and onsite source components.
// Retain both directions of each bond without forming its dense product.
inline int sign_bit(Cell parity, Cell cell) {
    int result = 0;
    for (int i = 0; i < 3; ++i)
        result ^= parity[i] && (cell[i] % 2 != 0);
    return result;
}
class LocalGraphs {
    const CompiledModel &model;
    std::vector<std::array<int, 2>> colors;

  public:
    explicit LocalGraphs(const CompiledModel &m) : model(m) {
        std::map<KernelKey, int> palette;
        for (const auto &op : m.terms) {
            std::array<int, 2> edge{};
            if (op.sites.size() == 2)
                for (int reverse = 0; reverse <= 1; ++reverse) {
                    KernelKey key;
                    for (const auto &f : op.factors) {
                        key.push_back(f.c.real());
                        key.push_back(f.c.imag());
                        append_matrix(key, reverse ? f.right : f.left);
                        append_matrix(key, reverse ? f.left : f.right);
                    }
                    edge[reverse] =
                        palette.try_emplace(std::move(key), int(palette.size()) + 1).first->second;
                }
            colors.push_back(edge);
        }
    }
    topology::Lattice lattice() const {
        std::vector<int> basis(model.frames.size());
        std::iota(basis.begin(), basis.end(), 0);
        topology::Lattice result(std::move(basis));
        for (std::size_t j = 0; j < model.terms.size(); ++j) {
            auto &v = model.terms[j].sites;
            if (v.size() == 1)
                continue;
            if (v.size() != 2)
                throw std::invalid_argument("abstract_graphs requires one- or two-block terms");
            result.link(v[0].basis, v[1].basis, v[1].cell - v[0].cell, colors[j][0], colors[j][1]);
        }
        return result;
    }
    CanonicalGraph operator()(const Cluster &c, const std::vector<Site> &sites, Cell parity = {},
                              std::uint64_t cut = 0) const {
        int n = int(sites.size());
        Graph g{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), {}};
        for (auto &site : sites) {
            // A cut colors the vertices in the supplied site order. Keep
            // the onsite bit and the staggered sign independent of it.
            int color = 4 * site.basis + 2 * sign_bit(parity, site.cell);
            if (cut & 1)
                color += 4 * int(model.frames.size());
            g.vertices.push_back(color);
            cut >>= 1;
        }
        for (auto i : c) {
            const auto &op = model.terms.at(i.term);
            auto index = [&](Site site) {
                site.cell = site.cell + i.origin;
                auto it = std::lower_bound(sites.begin(), sites.end(), site);
                if (it == sites.end() || *it != site)
                    throw std::logic_error("missing finite graph vertex");
                return int(it - sites.begin());
            };
            int a = index(op.sites.front());
            if (op.sites.size() == 1) {
                if (g.vertices[a] % 2)
                    throw std::logic_error("duplicate onsite support");
                ++g.vertices[a];
                continue;
            }
            int b = index(op.sites[1]);
            if (g.edges[a][b])
                throw std::logic_error("duplicate finite edge");
            g.edges[a][b] = colors[i.term][0];
            g.edges[b][a] = colors[i.term][1];
        }
        return canonical_graph(g);
    }
};
// Co-locate equal finite kernels before making worker batches. Storage
// for the temporary index is released before solving. Incomplete levels
// are left in enumeration order when the key budget would be exceeded.
inline std::size_t collate(const Prepared &p, const LocalGraphs &graphs,
                           std::vector<Cluster> &clusters, std::size_t budget) {
    std::size_t peak = 0;
    for (std::size_t i = 0; i < clusters.size();) {
        auto j = i + 1;
        while (j < clusters.size() && clusters[j].size() == clusters[i].size())
            ++j;
        std::size_t bytes = (j - i) * (sizeof(Cluster) + 2 * sizeof(std::size_t));
        if (j - i >= 128 && bytes < budget) {
            std::map<GraphKey, std::vector<std::size_t>> index;
            bool full = true;
            for (auto k = i; k < j; ++k) {
                auto key = graphs(clusters[k], cluster_sites(p, clusters[k])).key;
                if (!index.contains(key)) {
                    auto extra = key.capacity() * sizeof(int) + 128;
                    if (extra > budget - bytes) {
                        full = false;
                        break;
                    }
                    bytes += extra;
                }
                index[std::move(key)].push_back(k);
            }
            peak = std::max(peak, bytes);
            if (full) {
                std::vector<Cluster> ordered;
                ordered.reserve(j - i);
                for (const auto &[key, group] : index)
                    for (auto k : group)
                        ordered.push_back(std::move(clusters[k]));
                std::move(ordered.begin(), ordered.end(), clusters.begin() + i);
            }
        }
        i = j;
    }
    return peak;
}
} // namespace glc::local_detail
