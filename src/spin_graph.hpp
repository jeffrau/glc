#pragma once
#include "colored_graph.hpp"
#include "finite_kernels.hpp"
#include <optional>

namespace glc::spin_graph {
// Canonical indices -> indices of THIS embedding. Rows follow retained levels,
// columns follow actual probe occurrences (including duplicate operators).
struct Layout {
    std::vector<int> rows, columns;
};
struct Label {
    GraphKey key;
    Layout layout;
    std::size_t doubles = 0;
};

class Model {
    const Prepared &p;
    ExcitationSpace space;
    using Directed = std::pair<int, int>;
    std::map<KernelKey, int> operators;
    std::map<GraphKey, int> colors;
    std::vector<int> vertices;
    std::vector<Directed> perturbations, references;
    int intern(KernelKey);
    Directed oriented(const Matrix &, int, int);

  public:
    Model(const Prepared &, const ExcitationSpace &);
    // Exact colour of the diagonal interaction, oriented active -> exterior.
    int reference_color(int bond, bool reversed) const {
        const auto &edge = references.at(bond);
        return reversed ? edge.second : edge.first;
    }
    bool unique_embeddings(const std::vector<std::size_t> &) const;
    Label operator()(const Cluster &, const std::vector<Site> &,
                     const std::vector<LocalPairProbe> &);
};

FiniteResponse restore(const FiniteResponse &, const Layout &, const Layout &);
FinitePair restore(const FinitePair &, const Layout &, const Layout &);

// Admit a representative before scheduling so serial and parallel traversals
// make identical decisions. References survive rehash, never a level change.
// Normally save the finite answer before subtraction. At maximal order a
// coupled spin owner may instead save the single remaining linked power.
template <class T> class Cache {
    struct Entry {
        Layout layout;
        T value;
        Real norm = 0;
    };
    std::unordered_map<GraphKey, Entry, GraphHash> entries;
    std::optional<Model> model;
    CacheStats &stats;
    std::size_t limit, order, used = 0, level = 0;
    bool unique = false, joint;

  public:
    struct Use {
        Entry *entry = nullptr;
        Layout target;
        bool hit = false, linked = false;
        Real norm() const {
            return entry->norm;
        }
        T restored() const {
            return restore(entry->value, entry->layout, target);
        }
        void save(const T &v, Real norm = 0) const {
            if (entry && !hit) {
                entry->value = v;
                entry->norm = norm;
            }
        }
    };
    Cache(const Prepared &p, const Limits &l, std::size_t n, CacheStats &s, std::size_t budget,
          const ExcitationSpace &space = {}, bool coupled = false)
        : stats(s), limit(budget), order(n), joint(coupled) {
        if (limit && l.excitation_graphs && (p.ising || l.high_field_graphs))
            model.emplace(p, space);
    }
    bool enabled() const {
        return model.has_value();
    }
    // Only valid for connected bond sets with a complete, fixed set of
    // onsite probe columns per basis atom and no probe-only spectators.
    void complete_onsite(const std::vector<std::size_t> &counts) {
        unique = model && model->unique_embeddings(counts);
    }
    Use lookup(std::size_t size, const Cluster &c, const std::vector<Site> &sites,
               const std::vector<LocalPairProbe> &probes, bool linked = false) {
        if (!model)
            return {};
        if (unique) {
            ++stats.misses;
            return {};
        }
        if (level != size) {
            entries.clear();
            level = size;
            used = 0;
        }
        auto g = (*model)(c, sites, probes);
        if (joint)
            g.key.push_back(linked); // Never mix linked and finite entries.
        if (auto it = entries.find(g.key); it != entries.end()) {
            ++stats.hits;
            return {&it->second, std::move(g.layout), true, linked};
        }
        ++stats.misses;
        // Linked entries retain one dense power and the scalar vacuum series.
        const std::size_t powers = linked ? 1 : order + 1;
        const std::size_t r = g.layout.rows.size(), k = probes.size();
        const std::size_t b = std::is_same_v<T, FinitePair> ? r * (r - 1) / 2 + g.doubles : 0;
        const std::size_t extra =
            joint ? 2 * (sizeof(Matrix) + 64) + sizeof(Complex) * (r + b) * r : 0;
        const std::size_t bytes =
            512 + sizeof(Entry) +
            sizeof(int) *
                (g.key.capacity() + g.layout.rows.capacity() + g.layout.columns.capacity()) +
            b * 2 * sizeof(std::pair<int, int>) +
            (order + 1) * sizeof(Complex) +
            powers * (extra + 5 * (sizeof(Matrix) + 64) +
                      sizeof(Complex) * (r * r + b * b + (r + b + 1) * k));
        if (bytes > limit - used)
            return {};
        auto &item = entries.try_emplace(std::move(g.key)).first->second;
        item.layout = std::move(g.layout);
        used += bytes;
        stats.bytes = std::max(stats.bytes, used);
        ++stats.entries;
        return {&item, {}, false, linked};
    }
};
} // namespace glc::spin_graph
