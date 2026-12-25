#include "nlce_sectors.hpp"
#include <Eigen/Eigenvalues>
#include <numeric>
#include <set>

namespace glc::experimental::nlce_detail {
// Search for a small commuting family, not the full group. Branch limits
// discard optimization opportunities only. Directed colours encode both
// orientations of the entire local Hamiltonian, including local dimensions.
std::vector<Perm> site_involutions(const Space &space, const Perm &tags) {
    const auto &g = space.h.graph;
    int n = int(g.vertices.size());
    std::vector<Perm> result;
    Perm p(n, -1), identity(n);
    std::iota(identity.begin(), identity.end(), 0);
    // A product of previously accepted involutions creates no new parity
    // sectors. Test membership on sites, before lifting to the Hilbert space.
    std::vector<Perm> subgroup{identity};
    int budget = 20000;
    auto search = [&](auto &&self, int i) -> void {
        if (--budget < 0 || result.size() >= 6)
            return;
        while (i < n && p[i] >= 0)
            ++i;
        if (i == n) {
            if (std::find(subgroup.begin(), subgroup.end(), p) != subgroup.end())
                return;
            for (auto &q : result)
                for (int j = 0; j < n; ++j)
                    if (p[q[j]] != q[p[j]])
                        return;
            for (Size k = 0, count = subgroup.size(); k < count; ++k) {
                Perm next(n);
                for (int j = 0; j < n; ++j)
                    next[j] = p[subgroup[k][j]];
                subgroup.push_back(std::move(next));
            }
            result.push_back(p);
            return;
        }
        for (int j = i; j < n && budget > 0; ++j)
            if (p[j] < 0 && tags[i] == tags[j] && g.vertices[i] == g.vertices[j]) {
                p[i] = j;
                p[j] = i;
                bool ok = true;
                for (int a : {i, j})
                    for (int b = 0; b < n; ++b)
                        if (p[b] >= 0)
                            ok &= g.edges[a][b] == g.edges[p[a]][p[b]] &&
                                  g.edges[b][a] == g.edges[p[b]][p[a]];
                if (ok)
                    self(self, i + 1);
                p[i] = p[j] = -1;
            }
    };
    search(search, 0);
    return result;
}

static std::vector<Perm> involutions(const Space &space, const Perm &tags) {
    std::vector<Perm> maps;
    for (auto &perm : site_involutions(space, tags)) {
        auto &map = maps.emplace_back(space.d, 0);
        for (int x = 0; x < space.d; ++x)
            for (Size i = 0; i < perm.size(); ++i)
                map[x] += (x / space.stride[i] % space.h.dims[i]) * space.stride[perm[i]];
    }
    // The reversal of the local basis is an exact involution only if each
    // term is invariant. It commutes with all equal-dimension permutations.
    bool flip = true;
    for (auto &a : space.h.terms)
        flip &= a.op->flip;
    if (flip) {
        auto &map = maps.emplace_back(space.d);
        std::iota(map.rbegin(), map.rend(), 0);
    }
    return maps;
}

std::vector<Perm> permutations(const Space &space) {
    return involutions(space, Perm(space.stride.size()));
}

namespace {
using Dense = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic>;

// A transposition must preserve the complete directed Hamiltonian graph.
// Unlike sites with the same environment up to a rotation, these sites
// can really be interchanged with every other site held fixed.
bool twins(const Graph &g, int a, int b) {
    if (g.vertices[a] != g.vertices[b] || g.edges[a][b] != g.edges[b][a])
        return false;
    for (int i = 0; i < int(g.vertices.size()); ++i)
        if (i != a && i != b && (g.edges[a][i] != g.edges[b][i] || g.edges[i][a] != g.edges[i][b]))
            return false;
    return true;
}

// Within a fixed multiset of local basis labels, diagonalize the commuting
// Jucys-Murphy sums J_k = sum_{i<k} (i k). Their integer eigenvalues (box
// contents) jointly label standard tableaux. Each path is a separate row,
// including *all* copies of the irrep. We never identify two probe traces
// just because two rows have equal energies.
struct Family {
    int width, dim = 1, paths = 0;
    std::vector<int> stride, radix, offset, path, reverse, phase;
    std::vector<std::vector<std::pair<int, Real>>> expand;
    int local(int x) const {
        int a = 0;
        for (int j = 0; j < int(stride.size()); ++j)
            a += (x / stride[j] % width) * radix[j];
        return a;
    }
    int swap(int x, int i, int j) const {
        return x + (x / radix[i] % width - x / radix[j] % width) * (radix[j] - radix[i]);
    }
    Family(const Space &s, const std::vector<int> &sites) : width(s.h.dims[sites[0]]) {
        for (int i : sites) {
            stride.push_back(s.stride[i]);
            radix.push_back(dim);
            dim *= width;
        }
        offset.assign(dim, 0);
        path.resize(dim);
        reverse.resize(dim);
        phase.assign(dim, 1);
        expand.resize(dim);
        std::map<std::vector<int>, std::vector<int>> orbits;
        for (int x = 0; x < dim; ++x) {
            std::vector<int> word;
            for (Size j = 0; j < stride.size(); ++j) {
                int digit = x / radix[j] % width;
                word.push_back(digit);
                offset[x] += digit * stride[j];
            }
            std::sort(word.begin(), word.end());
            orbits[word].push_back(x);
        }
        std::map<std::vector<int>, int> ids;
        for (auto &[word, orb] : orbits) {
            // Pair complementary multisets so total basis reversal is
            // represented by a signed permutation in the new coordinates.
            if (!expand[orb[0]].empty())
                continue;
            const bool self = std::binary_search(orb.begin(), orb.end(), dim - 1 - orb[0]);
            int n = int(orb.size());
            std::vector<int> index(dim, -1);
            for (int i = 0; i < n; ++i)
                index[orb[i]] = i;
            Dense basis(n, n);
            int assigned = 0;
            std::vector<int> key;
            auto split = [&](auto &&rec, const Dense &u, int k) -> void {
                const int length = int(stride.size());
                if (k == length + int(self)) {
                    auto [it, fresh] = ids.try_emplace(
                        std::vector<int>(key.begin(), key.begin() + length - 1), paths);
                    paths += fresh;
                    for (int j = 0; j < u.cols(); ++j) {
                        basis.col(assigned) = u.col(j);
                        int a = orb.at(assigned++), b = self ? a : dim - 1 - a;
                        path[a] = path[b] = it->second;
                        reverse[a] = b;
                        reverse[b] = a;
                        if (self)
                            phase[a] = key.back();
                        for (int i = 0; i < n; ++i) {
                            Real z = u(i, j);
                            if (z == 0)
                                continue;
                            expand[a].emplace_back(offset[orb[i]] - offset[a], z);
                            if (!self)
                                expand[b].emplace_back(offset[a] - offset[orb[i]], z);
                        }
                    }
                    return;
                }
                Dense applied = Dense::Zero(n, u.cols());
                for (int i = 0; i < n; ++i) {
                    if (k == length)
                        applied.row(i) = u.row(index[dim - 1 - orb[i]]);
                    else
                        for (int j = 0; j < k; ++j)
                            applied.row(i) += u.row(index[swap(orb[i], j, k)]);
                }
                Eigen::SelfAdjointEigenSolver<Dense> eig(u.transpose() * applied);
                check(eig.info() == Eigen::Success, "permutation projector failed");
                for (int j = 0; j < u.cols();) {
                    int value = int(std::round(eig.eigenvalues()[j])), end = j + 1;
                    while (end < u.cols() && std::round(eig.eigenvalues()[end]) == value)
                        ++end;
                    Dense cols = eig.eigenvectors().middleCols(j, end - j);
                    Dense sub = u * cols;
                    check((applied * cols - Real(value) * sub).norm() <
                              4096 * n * std::numeric_limits<Real>::epsilon(),
                          "inconsistent permutation projector");
                    // The final split only chooses a reversal-adapted basis.
                    // Its sign is not a tableau label.
                    key.push_back(value);
                    rec(rec, sub, k + 1);
                    key.pop_back();
                    j = end;
                }
            };
            split(split, Dense::Identity(n, n), 1);
            check(assigned == n, "incomplete permutation basis");
            check((basis.transpose() * basis - Dense::Identity(n, n)).norm() <
                      4096 * n * std::numeric_limits<Real>::epsilon(),
                  "nonorthogonal permutation basis");
        }
    }
};

// Use disjoint symmetric groups. Bound the local change of basis, not
// the physical site dimension. Large families can always use subgroups.
// A transposition transporting a whole connected component is left to
// component pairing, never imposed as an internal quantum number.
std::vector<Family> families(const Space &s, const std::vector<int> &component, Perm &tags,
                             Size budget, Size &reserved) {
    std::vector<Family> out;
    const int n = int(tags.size());
    for (int i = 0; i < n; ++i) {
        int d = s.h.dims[i];
        if (tags[i] || d < 2 || d > 16)
            continue;
        int dim = d;
        std::vector<int> sites{i};
        for (int j = i + 1; j < n && dim <= 256 / d; ++j) {
            if (tags[j] || !twins(s.h.graph, i, j))
                continue;
            bool inside = true;
            for (int x = 0; x < s.d && inside; ++x) {
                int y =
                    x + (x / s.stride[i] % d - x / s.stride[j] % d) * (s.stride[j] - s.stride[i]);
                inside = component[x] == component[y];
            }
            if (inside) {
                sites.push_back(j);
                dim *= d;
            }
        }
        while (sites.size() >= 2) {
            // The most balanced multiset has the largest orbit. Bound
            // retained sparse columns and nested local eigensolver scratch
            // before constructing the change of basis. Use a subgroup if
            // the requested budget is too tight.
            Size orbit = 1;
            for (Size k = 1; k <= sites.size(); ++k)
                orbit = orbit * k / (1 + (k - 1) / d);
            const Size columns = dim * (256 + 2 * orbit * sizeof(std::pair<int, Real>));
            const Size scratch = orbit * orbit * (10 + 6 * sites.size()) * sizeof(Real);
            const Size need = plus(reserved, plus(columns, scratch));
            if (need <= budget) {
                reserved = need;
                // Equal tags let a residual permutation exchange entire
                // families, preserving the local order of their factors.
                for (Size j = 0; j < sites.size(); ++j)
                    tags[sites[j]] = int(16 * sites.size() + j);
                out.emplace_back(s, sites);
                break;
            }
            sites.pop_back();
            dim /= d;
        }
    }
    return out;
}

struct Transform {
    const std::vector<Family> &groups;
    int key(int x) const {
        int result = 0;
        for (auto &g : groups)
            result = result * g.paths + g.path[g.local(x)];
        return result;
    }
    int flip(int x, int reversed, int &phase) const {
        for (auto &g : groups) {
            int a = g.local(x);
            reversed += g.offset[g.reverse[a]] - g.offset[g.dim - 1 - a];
            phase *= g.phase[a];
        }
        return reversed;
    }
    Size width(int x) const {
        Size total = 1;
        for (auto &g : groups)
            total *= g.expand[g.local(x)].size();
        return total;
    }
    void add(ThermalProjection &q, int x, Real c, int col, Size i = 0) const {
        if (i < groups.size()) {
            const auto &g = groups[i];
            for (auto [delta, z] : g.expand[g.local(x)])
                add(q, x + delta, c * z, col, i + 1);
            return;
        }
        if (q.head[x] < 0)
            q.support.push_back(x);
        q.entries.push_back({c, col, q.head[x]});
        q.head[x] = int(q.entries.size() - 1);
    }
};
} // namespace

SectorSizes thermal_sectors(const Space &s, const NLCERequest &r, const SectorConsumer &visit,
                            Size max_entries) {
    SectorSizes sizes;
    const auto sym = r.automorphisms ? permutations(s) : std::vector<Perm>{};
    sizes.generators = sym.size();
    auto components = s.components(true);
    std::vector<int> component(s.d), sign(s.d), label(s.d), queue;
    for (int i = 0; i < int(components.size()); ++i) {
        sizes.component = std::max(sizes.component, components[i].size());
        for (int x : components[i])
            component[x] = i;
    }
    Perm tags(s.stride.size());
    const Size linear = product(s.d, plus(512, product(r.points(), sizeof(Real))));
    const Size budget = r.limits.max_dense_workspace_bytes;
    auto groups =
        r.automorphisms && r.permutation_symmetry
            ? families(s, component, tags, budget > linear ? budget - linear : 0, sizes.workspace)
            : std::vector<Family>{};
    for (auto &g : groups)
        sizes.permutation_sites = std::max(sizes.permutation_sites, g.stride.size());
    Transform transform{groups};
    // Internal transpositions can preclude a commuting exchange of two
    // families. Search again on the ordered families. Identical dimensions
    // and group sizes give identical local changes of basis.
    auto outer = groups.empty() ? std::vector<Perm>{} : involutions(s, tags);
    const auto &residual = groups.empty() ? sym : outer;
    ThermalProjection q;
    if (visit) {
        q.head.assign(s.d, -1);
        q.support.reserve(sizes.component);
        q.entries.reserve(max_entries);
    }
    Size total = 0;
    std::vector<bool> used(components.size());
    for (int root = 0; root < int(components.size()); ++root) {
        if (used[root])
            continue;
        used[root] = true;
        const auto &indices = components[root];
        // Discover partners before streaming the first eigenvectors. Copy
        // the product-coordinate order along each path, including composites.
        std::vector<std::vector<int>> copies{indices};
        if (r.pair_sectors)
            for (Size j = 0; j < copies.size(); ++j)
                for (auto &p : sym) {
                    const auto &src = copies[j];
                    int to = component[p[src.front()]];
                    if (used[to] || components[to].size() != src.size() ||
                        !std::all_of(src.begin(), src.end(),
                                     [&](int x) { return component[p[x]] == to; }))
                        continue;
                    used[to] = true;
                    std::vector<int> copy;
                    copy.reserve(src.size());
                    for (int x : src)
                        copy.push_back(p[x]);
                    ++sizes.reused_components;
                    sizes.reused_states += src.size();
                    copies.push_back(std::move(copy));
                }
        std::vector<const Perm *> stabilizer;
        for (const auto &map : residual) {
            auto p = &map;
            if (indices.size() > 1 &&
                std::all_of(indices.begin(), indices.end(),
                            [&](int x) { return component[p->at(x)] == root; }) &&
                std::any_of(indices.begin(), indices.end(), [&](int x) { return p->at(x) != x; }))
                stabilizer.push_back(p);
        }
        std::map<int, std::vector<int>> sectors;
        for (int x : indices)
            sectors[transform.key(x)].push_back(x);
        Size covered = 0;
        for (auto &[key, states] : sectors) {
            std::vector<const Perm *> active;
            for (auto p : stabilizer)
                if ((*p)[0] != 0 || transform.key((*p)[states.front()]) == key)
                    active.push_back(p);
            for (unsigned character = 0; character < (1u << active.size()); ++character) {
                for (int x : states)
                    label[x] = -1;
                int m = 0;
                Size entries = 0;
                for (int x : states)
                    if (label[x] == -1) {
                        queue.clear();
                        queue.push_back(x);
                        label[x] = m;
                        sign[x] = 1;
                        bool valid = true;
                        for (Size j = 0; j < queue.size(); ++j)
                            for (Size k = 0; k < active.size(); ++k) {
                                const auto &p = *active[k];
                                int u = queue[j], y = p[u],
                                    z = (character & (1u << k)) ? -sign[u] : sign[u];
                                if (p[0] != 0)
                                    y = transform.flip(u, y, z);
                                if (label[y] == -1) {
                                    label[y] = m;
                                    sign[y] = z;
                                    queue.push_back(y);
                                } else
                                    valid &= label[y] == m && sign[y] == z;
                            }
                        if (!valid)
                            continue;
                        Real norm = 1 / std::sqrt(Real(queue.size()));
                        for (int u : queue) {
                            entries = plus(entries, transform.width(u));
                            if (visit) {
                                check(entries <= max_entries, "projector exceeds planned storage");
                                transform.add(q, u, norm * sign[u], m);
                            }
                        }
                        ++m;
                    }
                if (!m)
                    continue;
                sizes.entries = std::max(sizes.entries, entries);
                sizes.largest = std::max(sizes.largest, Size(m));
                ++sizes.blocks[m];
                covered += m;
                if (visit) {
                    q.dimension = m;
                    visit(q, copies);
                    for (int x : q.support)
                        q.head[x] = -1;
                    q.support.clear();
                    q.entries.clear();
                }
            }
        }
        check(covered == indices.size(), "incomplete projected component");
        total += covered * copies.size();
    }
    check(total == Size(s.d), "incomplete sector plan");
    return sizes;
}
} // namespace glc::experimental::nlce_detail
