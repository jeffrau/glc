#include "spin_graph.hpp"
#include <algorithm>
#include <numeric>
#include <set>
#include <tuple>

namespace glc::spin_graph {
int Model::intern(KernelKey k) {
    return operators.try_emplace(std::move(k), int(operators.size()) + 1).first->second;
}

// Spin products use the first local index as the fast index. Exchanging
// tensor factors is a permutation on both axes, never complex conjugation.
Model::Directed Model::oriented(const Matrix &op, int a, int b) {
    const int da = p.model->atoms[a].twice_spin + 1;
    const int db = p.model->atoms[b].twice_spin + 1;
    KernelKey f{1, Real(da), Real(db)}, r{1, Real(db), Real(da)};
    append_matrix(f, op);
    Matrix swapped(op.rows(), op.cols());
    auto swap = [=](int i) { return i / da + db * (i % da); };
    for (int j = 0; j < op.cols(); ++j)
        for (int i = 0; i < op.rows(); ++i)
            swapped(swap(i), swap(j)) = op(i, j);
    append_matrix(r, swapped);
    return {intern(std::move(f)), intern(std::move(r))};
}

Model::Model(const Prepared &prepared, const ExcitationSpace &levels)
    : p(prepared), space(resolve_excitation_space(*p.model, levels)) {
    for (int a = 0; a < int(p.model->atoms.size()); ++a) {
        const int d = p.model->atoms[a].twice_spin + 1;
        KernelKey data{0, Real(d)};
        // Include the full frozen environment. For Ising, retain the basis
        // label too, so an accidental equality of summed fields cannot
        // identify inequivalent endpoint contributions.
        if (p.ising)
            data.push_back(a);
        append_matrix(data, p.onsite[a]);
        // The high-field scheduler may share a ground calculation too.
        append_matrix(data, p.q_onsite[a]);
        data.insert(data.end(), space.levels[a].begin(), space.levels[a].end());
        vertices.push_back(intern(std::move(data)));
    }
    for (const auto &t : p.terms) {
        if (t.sites.size() == 1) {
            KernelKey v{2};
            append_matrix(v, t.h);
            perturbations.emplace_back(intern(std::move(v)), 0);
        } else {
            perturbations.push_back(oriented(t.h, t.sites.at(0).basis, t.sites.at(1).basis));
        }
    }
    // H0 acts on every internal reference bond, selected for V or not.
    // A missing neighbour is frozen. Its endpoint and reference level are
    // determined by the vertex basis and the full incident bond inventory.
    if (p.ising)
        for (std::size_t id = 0; id < p.model->bonds.size(); ++id) {
            const auto &b = p.model->bonds[id];
            Matrix diagonal = p.bond_h[id].diagonal().asDiagonal();
            if (diagonal.isZero(0))
                references.emplace_back(0, 0);
            else
                references.push_back(oriented(diagonal, b.a, b.b));
        }
}

// A cheap sufficient test for zero reuse. Vertex data and the number of
// nonzero onsite sources must determine the basis atom. At that atom each
// oriented bond colour must then determine a unique neighbouring site.
// Fixing one origin reconstructs the entire connected embedding.
bool Model::unique_embeddings(const std::vector<std::size_t> &counts) const {
    if (p.ising || counts.size() != vertices.size())
        return false;
    for (const auto &q : p.q_bonds)
        if (!q.isZero(0))
            return false;
    std::set<std::pair<int, std::size_t>> basis;
    for (std::size_t i = 0; i < vertices.size(); ++i)
        if (!basis.emplace(vertices[i], counts[i]).second)
            return false;
    std::set<std::pair<int, int>> incident;
    for (std::size_t i = 0; i < p.terms.size(); ++i) {
        auto &ends = p.terms[i].sites;
        if (ends.size() != 2 || !incident.emplace(ends[0].basis, perturbations[i].first).second ||
            !incident.emplace(ends[1].basis, perturbations[i].second).second)
            return false;
    }
    return true;
}

Label Model::operator()(const Cluster &cluster, const std::vector<Site> &sites,
                        const std::vector<LocalPairProbe> &probes) {
    const int n = sites.size();
    auto index = [&](Site site) {
        auto it = std::lower_bound(sites.begin(), sites.end(), site);
        if (it == sites.end() || *it != site)
            throw std::logic_error("spin graph missing a support site");
        return int(it - sites.begin());
    };
    // A diagonal slot describes a vertex. Other slots are ordered edges.
    // Keep H0, selected V and the multiset of insertions in separate fields.
    struct Slot {
        int reference = 0, term = 0;
        std::vector<int> sources;
    };
    std::vector<Slot> slots(n * n);
    auto slot = [&](int a, int b) -> Slot & { return slots.at(a * n + b); };
    Label out;
    std::vector<int> offsets{0};
    for (int i = 0; i < n; ++i) {
        int a = sites[i].basis;
        slot(i, i).reference = vertices[a];
        offsets.push_back(offsets.back() + space.levels[a].size());
        out.doubles += p.model->atoms[a].twice_spin >= 2;
        for (std::size_t id = 0; id < references.size(); ++id) {
            const auto &b = p.model->bonds[id];
            if (!references[id].first || a != b.a)
                continue;
            Site other{sites[i].cell + b.displacement, b.b};
            auto it = std::lower_bound(sites.begin(), sites.end(), other);
            if (it != sites.end() && *it == other) {
                int j = it - sites.begin();
                slot(i, j).reference = references[id].first;
                slot(j, i).reference = references[id].second;
            }
        }
    }
    for (const auto &x : cluster) {
        const auto &t = p.terms[x.term];
        auto endpoint = [&](Site a) {
            a.cell = a.cell + x.origin;
            return index(a);
        };
        int a = endpoint(t.sites.front()), b = endpoint(t.sites.back());
        if (slot(a, b).term)
            throw std::logic_error("duplicate perturbation on spin graph");
        slot(a, b).term = perturbations[x.term].first;
        if (a != b)
            slot(b, a).term = perturbations[x.term].second;
    }
    struct Column {
        int i, j;
        Directed op;
    };
    std::vector<Column> columns;
    for (const auto &q : probes) {
        int i = index(q.sites.front()), j = index(q.sites.back());
        Directed op;
        if (i == j) {
            KernelKey data{3};
            append_matrix(data, *q.op);
            op = {intern(std::move(data)), 0};
        } else {
            op = oriented(*q.op, sites[i].basis, sites[j].basis);
            slot(j, i).sources.push_back(op.second);
        }
        slot(i, j).sources.push_back(op.first);
        columns.push_back({i, j, op});
    }
    Graph g{{}, std::vector<std::vector<int>>(n, std::vector<int>(n)), {}};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            auto &s = slot(i, j);
            if (!s.reference && !s.term && s.sources.empty())
                continue;
            GraphKey k{s.reference, s.term};
            std::sort(s.sources.begin(), s.sources.end());
            k.insert(k.end(), s.sources.begin(), s.sources.end());
            int color = colors.try_emplace(std::move(k), int(colors.size()) + 1).first->second;
            if (i == j)
                g.vertices.push_back(color);
            else
                g.edges[i][j] = color;
        }
    auto canonical = canonical_graph(g);
    out.key = std::move(canonical.key);
    std::vector<int> rank(n);
    for (int k = 0; k < n; ++k) {
        int i = canonical.order[k];
        rank[i] = k;
        for (int row = offsets[i]; row < offsets[i + 1]; ++row)
            out.layout.rows.push_back(row);
    }
    // Different columns can describe the same insertion. In that case any
    // bijection is valid. The original root, channel and shift stay outside.
    auto address = [&](int k) {
        auto [i, j, op] = columns[k];
        int a = rank[i], b = rank[j];
        return a <= b ? std::tuple{a, b, op.first} : std::tuple{b, a, op.second};
    };
    out.layout.columns.resize(columns.size());
    std::iota(out.layout.columns.begin(), out.layout.columns.end(), 0);
    std::stable_sort(out.layout.columns.begin(), out.layout.columns.end(),
                     [&](int i, int j) { return address(i) < address(j); });
    return out;
}

namespace {
// Permutations here are gathers from the saved answer into the target.
std::vector<int> gather(const std::vector<int> &from, const std::vector<int> &to) {
    if (from.size() != to.size())
        throw std::logic_error("inconsistent spin graph layout");
    std::vector<int> map(to.size());
    for (std::size_t i = 0; i < to.size(); ++i)
        map.at(to[i]) = from[i];
    return map;
}
std::vector<Matrix> permute(const std::vector<Matrix> &v, const std::vector<int> &r,
                            const std::vector<int> &c) {
    std::vector<Matrix> result;
    result.reserve(v.size());
    for (const auto &x : v) {
        if (x.rows() != int(r.size()) || x.cols() != int(c.size()))
            throw std::logic_error("inconsistent spin graph matrix");
        auto &y = result.emplace_back(x.rows(), x.cols());
        for (int j = 0; j < x.cols(); ++j)
            for (int i = 0; i < x.rows(); ++i)
                y(i, j) = x(r[i], c[j]);
    }
    return result;
}
} // namespace

FiniteResponse restore(const FiniteResponse &f, const Layout &from, const Layout &to) {
    auto rows = gather(from.rows, to.rows);
    return {permute(f.hopping, rows, rows),
            permute(f.transitions, rows, gather(from.columns, to.columns))};
}

FinitePair restore(const FinitePair &f, const Layout &from, const Layout &to) {
    auto rows = gather(from.rows, to.rows), inverse = gather(to.rows, from.rows);
    auto columns = gather(from.columns, to.columns);
    FinitePair result;
    result.vacuum = f.vacuum;
    result.perturbation_norm = f.perturbation_norm;
    std::vector<std::pair<std::pair<int, int>, int>> pairs;
    for (auto [i, j] : f.pairs)
        pairs.emplace_back(std::minmax(inverse.at(i), inverse.at(j)), int(pairs.size()));
    std::sort(pairs.begin(), pairs.end());
    std::vector<int> indices;
    for (auto [sites, k] : pairs) {
        result.pairs.push_back(sites);
        indices.push_back(k);
    }
    result.hopping = permute(f.hopping, rows, rows);
    result.interaction = permute(f.interaction, indices, indices);
    // The joint single block differs from the isolated hopping. Conversion
    // maps a single ket to an unordered pair, including on-site doubles.
    result.single_block = permute(f.single_block, rows, rows);
    result.conversion = permute(f.conversion, indices, rows);
    result.single_transitions = permute(f.single_transitions, rows, columns);
    result.pair_transitions = permute(f.pair_transitions, indices, columns);
    result.vacuum_transitions = permute(f.vacuum_transitions, {0}, columns);
    return result;
}
} // namespace glc::spin_graph
