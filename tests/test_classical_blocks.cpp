#include "classical_diagrams.hpp"
#include <iostream>
#include <numeric>
#include <random>

using namespace glc::classical;
using namespace glc::classical::blocks;

namespace {
// Compare with a tree keyed directly by the two label vectors. This
// simultaneously checks key boundaries, unsigned lexicographic order,
// exact duplicate reduction and worker-count independence.
void polynomial_check(bool single, int workers) {
    using Key = std::pair<std::vector<int>, std::vector<int>>;
    std::map<Key, Integer> expected;
    std::vector<Accumulator> parts;
    for (int i = 0; i < workers; ++i)
        parts.emplace_back(32 << 20, single);
    std::mt19937 rng(7306);
    constexpr int labels[] = {0, 1, 126, 127, 128, 253, 254, 255, 256, 65535, 65536, INT_MAX};
    auto contribute = [&](const Monomial &key, int worker) {
        Integer value = (Integer(1) << (rng() % 300)) + rng();
        parts[worker].coefficient(key) += value;
        expected[{key.vertices, key.bonds}] += value;
    };
    for (int label : labels) {
        for (int k = 1; k <= capacity; ++k) {
            Monomial key{{0, label}, std::vector<int>(k, single ? 0 : label)};
            contribute(key, 0);
            if (k >= 3)
                key.vertices.resize(k, label);
            contribute(key, 0);
        }
    }
    for (int j = 0; j < 2000; ++j) {
        Monomial key;
        auto fill = [&](auto &v, int n) {
            for (int i = 0; i < n; ++i)
                v.push_back(labels[rng() % std::size(labels)]);
            std::sort(v.begin(), v.end());
        };
        int k = 2 + rng() % (capacity - 1);
        fill(key.vertices, 2 + rng() % (k - 1));
        if (single)
            key.bonds.resize(k);
        else
            fill(key.bonds, k);
        // Repeat both locally and across runs. Leave an empty worker.
        contribute(key, 0);
        contribute(key, 0);
        if (workers > 2)
            contribute(key, 1 + rng() % (workers - 2));
    }
    for (auto &part : parts)
        part.order();
    auto actual = merge(parts);
    require(actual.terms.size() == expected.size(), "wrong number of monomials");
    auto it = expected.begin();
    Monomial key;
    for (const auto &[code, value] : actual.terms) {
        key.unpack(code, actual.single);
        require(Key(key.vertices, key.bonds) == it->first, "monomial key or order changed");
        require(value == it->second, "incorrect merged multiplicity");
        ++it;
    }
}

// Test articulation and two-colouring independently of ear generation.
bool connected(const Shape &g, int removed) {
    Mask wanted = below(g.n);
    if (removed >= 0)
        wanted ^= bit(removed);
    Mask component = bit(first(wanted));
    for (;;) {
        Mask next = component;
        for (int v = 0; v < g.n; ++v)
            if (component & bit(v))
                next |= g.adj[v] & wanted;
        if (next == component)
            return component == wanted;
        component = next;
    }
}

bool bipartite(const Shape &g) {
    for (Mask colours = 0; colours <= below(g.n); ++colours) {
        bool ok = true;
        for (int i = 0; i < g.n; ++i) {
            Mask same = (colours & bit(i)) ? colours : ~colours;
            ok &= !(same & g.adj[i]);
        }
        if (ok)
            return true;
    }
    return false;
}

using Shapes = std::map<Shape, Count>;

// Construct an orbit independently by moving both endpoints of every
// labelled edge. Test every distinct image, including stabilizer ties.
void orbit_check(const Shape &g, const std::vector<std::vector<int>> &permutations) {
    auto edges = lines(g);
    Space workspace{1 << 20}, small{1};
    auto group = block_actions(g, permutations.size(), edges, workspace);
    require(block_actions(g, permutations.size(), edges, small).empty(),
            "tiny workspace should use direct enumeration");
    if (group.empty()) {
        require(permutations.size() == 1 || permutations.size() > 128,
                "missing action for a small nontrivial group");
        return;
    }
    require(group.size() == permutations.size(), "wrong number of graph actions");
    Components axes;
    axes.reversed = {0, 2, 1, 3};
    std::mt19937 rng(293 + g.n);
    int e = int(edges.size());
    using Word = std::array<int, 3 * capacity>;
    for (int trial = 0; trial < 24; ++trial) {
        Word original{};
        for (int i = 0; i < g.n; ++i)
            original[i] = trial % 4 >= 2 ? rng() % 3 : 0;
        for (int i = 0; i < e; ++i) {
            original[g.n + i] = trial % 2 ? rng() % 4 : 0;
            original[g.n + e + i] = trial < 4 ? 1 : 1 + rng() % 3;
        }
        std::set<Word> orbit;
        for (const auto &perm : permutations) {
            Word image{};
            for (int i = 0; i < g.n; ++i)
                image[perm[i]] = original[i];
            for (int i = 0; i < e; ++i) {
                auto [x, y] = edges[i];
                int a = perm[x], b = perm[y], type = original[g.n + i];
                if (a < b) {
                    std::swap(a, b);
                    type = axes.reversed[type];
                }
                int j = int(std::find(edges.begin(), edges.end(), std::pair{a, b}) - edges.begin());
                require(j < e, "lost an edge in the permutation");
                image[g.n + j] = type;
                image[g.n + e + j] = original[g.n + e + i];
            }
            orbit.insert(image);
        }
        for (const auto &image : orbit) {
            auto types = image.data() + g.n;
            int count = decoration_orbit(group, axes, trial % 4 == 0, g.n, e, image.data(), types,
                                         types + e);
            int expected = image == *orbit.begin() ? int(orbit.size()) : 0;
            require(count == expected, "wrong representative or stabilizer multiplicity");
        }
    }
}

Count permutation_check(const Shape &g) {
    std::vector<int> perm(g.n);
    std::iota(perm.begin(), perm.end(), 0);
    std::vector<std::vector<int>> automorphisms;
    do {
        Shape image;
        image.n = g.n;
        for (int a = 0; a < g.n; ++a)
            for (int b = 0; b < a; ++b)
                if (g.adj[a] & bit(b))
                    image.join(perm[a], perm[b]);
        if (image == g)
            automorphisms.push_back(perm);
        auto label = Canonical(image);
        require(label.best == g, "canonical adjacency changed under permutation");
    } while (std::next_permutation(perm.begin(), perm.end()));
    orbit_check(g, automorphisms);
    return automorphisms.size();
}
} // namespace

int main() {
    for (bool single : {false, true}) {
        polynomial_check(single, 1);
        polynomial_check(single, 7);
    }
    std::vector<Accumulator> empty;
    empty.emplace_back(1, false);
    require(merge(empty).terms.empty(), "empty polynomial gained a term");
    bool limited = false;
    try {
        empty.front().coefficient({{0, 1}, {0}});
    } catch (const std::runtime_error &) {
        limited = true;
    }
    require(limited, "missing polynomial workspace limit");

    Shapes all, expected[2];
    // Every labelled simple graph on two through six vertices, including
    // graphs with disconnected components, twin vertices and stabilizers.
    for (int n = 2; n <= 6; ++n) {
        int slots = n * (n - 1) / 2;
        for (Mask edges = 0; edges < bit(slots); ++edges) {
            Shape g;
            g.n = n;
            int k = 0;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < i; ++j)
                    if (edges & bit(k++))
                        g.join(i, j);
            auto key = Canonical(g);
            auto [it, fresh] = all.try_emplace(key.best, key.aut);
            require(it->second == key.aut, "inconsistent stabilizer");
            if (!fresh)
                continue;
            require(permutation_check(key.best) == key.aut, "wrong automorphism count");
            bool block = connected(g, -1);
            for (int j = 0; j < n && block; ++j)
                block = connected(g, j);
            if (!block || std::popcount(edges) + std::popcount(g.odd()) / 2 > 10)
                continue;
            expected[0].insert(*it);
            if (bipartite(g))
                expected[1].insert(*it);
        }
    }
    require(all.size() == 2 + 4 + 11 + 34 + 156, "missing or merged graph classes");
    for (int b : {0, 1}) {
        Space space{32 << 20};
        Catalogue generated(10, b, 100000, space, {}, 1);
        Shapes actual;
        for (auto &level : generated.levels)
            for (auto &entry : level)
                if (entry.first.n <= 6)
                    require(actual.insert(entry).second, "duplicate block");
        require(actual == expected[b], "ear catalogue disagrees with exhaustive generation");
    }
    bool guarded = false;
    try {
        product(std::numeric_limits<Count>::max(), 2);
    } catch (const std::overflow_error &) {
        guarded = true;
    }
    require(guarded, "count product overflow did not fail");
    std::cout << "Validated " << all.size() << " unlabelled graph classes\n";
}
