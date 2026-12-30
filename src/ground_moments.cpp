#include "inventory_budget.hpp"
#include "ground_moments.hpp"
#include "compensated_sum.hpp"
#include "ground_clusters.hpp"
#include "local_graphs.hpp"
#include "site_order.hpp"

namespace glc::experimental {
namespace {
using namespace local_detail;
using Row = MomentRow;
using Wave = std::vector<Vector>;
using Key = std::pair<int, HoppingKey>;

struct Weight {
    std::map<int, Row> means;
    std::map<Key, Row> pairs;
    std::size_t states = 0;
    bool compact = false;

    void subtract(const Weight &other) {
        auto minus = [](auto &table, const auto &child) {
            for (auto &[key, row] : child) {
                auto &dest = table.try_emplace(key, row.size()).first->second;
                for (std::size_t i = 0; i < row.size(); ++i)
                    dest[i] -= row[i];
            }
        };
        minus(means, other.means);
        minus(pairs, other.pairs);
    }
};

// A split bond probe can have pieces on either endpoint. Retain the original
// component and anchor for phases, even when only the second site is active.
struct Probe {
    int id;
    FactoredOperator op;
    FactoredOperator adjoint;
};
struct Placement {
    int id;
    Cell origin;
    int marker;
};

Complex inner(const Wave &a, const Wave &b, int n) {
    Complex sum{}, error{};
    for (int k = 0; k <= n; ++k) {
        int size = a[k].size();
        for (int i = 0; i < size; i += 32) {
            int count = std::min(32, size - i);
            detail::add_compensated(sum, error,
                                    a[k].segment(i, count).dot(b[n - k].segment(i, count)));
        }
    }
    return sum + error;
}

// u_s = (ad_H^s Q)|psi>. Every operation is on Taylor coefficients.
// D is H0 measured from the bare vacuum, so E starts at degree one.
Wave advance(const Wave &u, const std::vector<Real> &d, const Sparse &v, const Row &e) {
    Wave next(u.size());
    for (std::size_t n = 0; n < u.size(); ++n) {
        auto &w = next[n];
        w.resize(d.size());
        for (int i = 0; i < w.size(); ++i)
            w[i] = d[i] * u[n][i];
        if (n)
            w.noalias() += v * u[n - 1];
        for (std::size_t j = 1; j <= n; ++j)
            if (e[j] != Complex{})
                w.noalias() -= e[j] * u[n - j];
        if (!w.allFinite())
            throw std::overflow_error("nonfinite ground moment wave");
    }
    return next;
}

// Apply Q(H-E)^(-1)Q to a wave already orthogonal to the normalized
// perturbative vacuum. The excited rows are triangular in Taylor order.
// The missing vacuum row follows from <psi|x>=0 at EACH order, since
// psi[0] is the bare vacuum. Excited degeneracies never enter denominators.
Wave reduced_inverse(const Wave &b, const Wave &psi, const std::vector<Real> &d, const Sparse &v,
                     const Row &e) {
    Wave x(b.size());
    for (std::size_t n = 0; n < b.size(); ++n) {
        auto &w = x[n];
        w = b[n];
        if (n)
            w.noalias() -= v * x[n - 1];
        for (std::size_t j = 1; j <= n; ++j)
            if (e[j] != Complex{})
                w.noalias() += e[j] * x[n - j];
        // GroundClusters has checked all reference excitation energies.
        for (int i = 1; i < w.size(); ++i)
            w[i] /= d[i] - d[0];
        w[0] = 0;
        w[0] = -inner(psi, x, int(n));
        if (!w.allFinite())
            throw std::overflow_error("nonfinite inverse ground moment wave");
    }
    return x;
}

struct Kernel {
    int n;
    const std::vector<int> &powers;
    const std::vector<Placement> &placed;
    const Space &space;
    const std::vector<Action> &q;
    int markers;
    Weight &w;
    bool include_means;

    void run(const std::vector<Action> &h, Workspace &pool, std::size_t budget) const {
        int m = placed.size(), d = space.size();
        bool zero = std::binary_search(powers.begin(), powers.end(), 0);
        const long double vector_bytes =
            (sizeof(Complex) * static_cast<long double>(d) + sizeof(Vector)) * (n + 1);
        // Norm, perturbative vacuum, scalar energies and one matvec scratch.
        // The result tables survive the kernel and are separate from dense waves.
        const long double fixed = 5 * vector_bytes + sizeof(Complex) * (n + 1.L) * (m + 1);
        if (fixed + 2 * std::min(m, 2) * vector_bytes > budget)
            throw std::length_error("ground moments exceed max_local_workspace_bytes");
        int fit = int(std::min<long double>(m, (budget - fixed) / (2 * vector_bytes)));
        int block = fit == m ? m : fit / 2;
        Workspace::Lease lease(pool, std::size_t(fixed + 2 * fit * vector_bytes));
        auto v = space.embed(h);
        Row energy;
        auto psi = finite_vacuum_series(space.energies, v, n, energy);
        auto source = [&](int i) {
            Wave result(n + 1, Vector::Zero(d));
            for (int col = 0; col < d; ++col)
                space.projected(col, q[i], [&](int row, Complex z) {
                    for (int k = 0; k <= n; ++k)
                        result[k][row] += z * psi[k][col];
                });
            return result;
        };

        // Recompute a tile only if storing all component waves exceeds the budget.
        for (int x = 0; x < m; x += block)
            for (int y = x; y < m; y += block) {
                std::vector<int> ids;
                for (int i = x; i < std::min(x + block, m); ++i)
                    ids.push_back(i);
                int split = ids.size();
                if (x != y)
                    for (int i = y; i < std::min(y + block, m); ++i)
                        ids.push_back(i);
                int count = ids.size();
                std::vector<Wave> u;
                std::vector<Row> means(count);
                for (int a = 0; a < count; ++a) {
                    int i = ids[a];
                    u.push_back(source(i));
                    if (!zero && powers.front() >= 0)
                        continue;
                    auto &mean = means[a];
                    for (int j = 0; j <= n; ++j)
                        mean.push_back(inner(psi, u.back(), j));
                    if ((zero || include_means) && x == y && markers < 2) {
                        auto &row = w.means.try_emplace(placed[i].id, n + 1).first->second;
                        for (int j = 0; j <= n; ++j)
                            row[j] += mean[j];
                    }
                }
                auto contract = [&](int power, const auto &left, const auto &right) {
                    for (int a = 0; a < split; ++a)
                        for (int b = (x == y ? a : split); b < count; ++b) {
                            const auto &l = placed[ids[a]], &r = placed[ids[b]];
                            if (markers == 2 && l.marker == r.marker)
                                continue;
                            auto delta = r.origin - l.origin;
                            auto &ab = w.pairs.try_emplace(Key{power, {l.id, r.id, delta}}, n + 1)
                                           .first->second;
                            auto &ba =
                                w.pairs.try_emplace(Key{power, {r.id, l.id, Cell{} - delta}}, n + 1)
                                    .first->second;
                            for (int j = 0; j <= n; ++j) {
                                Complex z = inner(left[a], right[b], j);
                                if (power == 0)
                                    for (int k = 0; k <= j; ++k)
                                        z -= std::conj(means[a][k]) * means[b][j - k];
                                if (!std::isfinite(z.real()) || !std::isfinite(z.imag()))
                                    throw std::overflow_error("nonfinite ground frequency moment");
                                if (a == b)
                                    z = checked_real(z, "diagonal frequency moment");
                                ab[j] += z;
                                if (a != b)
                                    ba[j] += std::conj(z);
                            }
                        }
                };
                if (zero)
                    contract(0, u, u);
                auto evaluate = [&](int sign, int maximum) {
                    for (int k = 1; k <= (maximum + 1) / 2; ++k) {
                        std::vector<Wave> next;
                        next.reserve(count);
                        for (auto &wave : u)
                            next.push_back(
                                sign > 0 ? advance(wave, space.energies, v, energy)
                                         : reduced_inverse(wave, psi, space.energies, v, energy));
                        int odd = sign * (2 * k - 1), even = sign * (2 * k);
                        if (std::binary_search(powers.begin(), powers.end(), odd))
                            contract(odd, u, next);
                        if (std::binary_search(powers.begin(), powers.end(), even))
                            contract(even, next, next);
                        u.swap(next);
                    }
                };
                if (powers.back() > 0)
                    evaluate(1, powers.back());
                if (powers.front() < 0) {
                    // Rebuild mixed-sign tiles instead of retaining a third
                    // wave per probe. Project out the full elastic series.
                    for (int a = 0; a < count; ++a) {
                        if (powers.back() > 0)
                            u[a] = source(ids[a]);
                        for (int j = 0; j <= n; ++j)
                            for (int k = 0; k <= j; ++k)
                                u[a][j].noalias() -= means[a][k] * psi[j - k];
                    }
                    evaluate(-1, -powers.front());
                }
            }
    }
};

// Represent a general two-site spin matrix with the first index varying
// fastest. Use matrix units on the smaller site to bound the factor storage.
FactoredOperator factor(const Prepared &p, const std::vector<Site> &sites, const Matrix &a) {
    FactoredOperator op;
    op.sites = sites;
    if (sites.size() == 1) {
        op.factors.push_back({1, a, {}});
        return op;
    }
    int l = p.onsite[sites[0].basis].rows(), r = p.onsite[sites[1].basis].rows();
    int small = std::min(l, r), big = std::max(l, r);
    for (int i = 0; i < small; ++i)
        for (int j = 0; j < small; ++j) {
            Matrix block(big, big);
            if (r <= l)
                block = a.block(i * l, j * l, l, l);
            else
                for (int y = 0; y < r; ++y)
                    for (int x = 0; x < r; ++x)
                        block(x, y) = a(i + x * l, j + y * l);
            if (block.isZero(0))
                continue;
            Matrix unit = Matrix::Zero(small, small);
            unit(i, j) = 1;
            if (r <= l)
                op.factors.push_back({1, std::move(block), std::move(unit)});
            else
                op.factors.push_back({1, std::move(unit), std::move(block)});
        }
    return op;
}

struct Driver : GroundClusters {
    std::vector<int> powers;
    bool marked = false, include_means = false;
    std::vector<Probe> sources;
    std::vector<std::vector<int>> roots;
    GroundMoments out;

    Driver(const CompiledModel &model, const Prepared *p, const Model &geometry, int order,
           Limits opts, const std::vector<int> &requested)
        : GroundClusters(model, p, geometry, order, std::move(opts)), powers(requested) {
        if (powers.empty())
            throw std::invalid_argument("missing frequency powers");
        std::sort(powers.begin(), powers.end());
        if (powers.front() <= -std::numeric_limits<int>::max() ||
            powers.back() == std::numeric_limits<int>::max() ||
            std::adjacent_find(powers.begin(), powers.end()) != powers.end())
            throw std::invalid_argument("provide distinct signed integer frequency powers");
        for (int power : powers)
            out.moments[power];
    }

    int component(int channel, std::string id, Vec3 center, Complex constant) {
        int k = out.components.size();
        out.components.push_back({channel, std::move(id), std::move(center)});
        if (include_means || out.moments.contains(0))
            out.means.emplace_back(n + 1)[0] = constant;
        return k;
    }
    void insert(int id, FactoredOperator op) {
        if (op.factors.empty())
            return;
        auto adj = op;
        for (auto &f : adj.factors) {
            f.c = std::conj(f.c);
            f.left = f.left.transpose(true);
            if (f.right.size())
                f.right = f.right.transpose(true);
        }
        sources.push_back({id, std::move(op), std::move(adj)});
    }

    // Freeze a missing endpoint of a bond probe just as for V. Each piece
    // retains the original probe center, origin, and coefficient label.
    void spin_source(int channel, std::string name, Vec3 center, const std::vector<Site> &sites,
                     Matrix a) {
        Complex vacuum = a(0, 0);
        int id = component(channel, std::move(name), std::move(center), vacuum);
        a.diagonal().array() -= vacuum;
        if (limits.site_clusters && sites.size() == 2) {
            int dim = spin->onsite[sites[0].basis].rows(), other = a.rows() / dim;
            for (int side = 0; side < 2; ++side) {
                int d = side ? other : dim, stride = side ? dim : 1, step = side ? 1 : dim;
                Matrix one(d, d);
                for (int i = 0; i < d; ++i)
                    for (int j = 0; j < d; ++j) {
                        auto value = one(i, j) = a(i * stride, j * stride);
                        for (int k = 0; k < a.rows() / d; ++k)
                            a(i * stride + k * step, j * stride + k * step) -= value;
                    }
                if (!one.isZero(0))
                    insert(id, factor(*spin, {sites[side]}, one));
            }
        }
        if (!a.isZero(0))
            insert(id, factor(*spin, sites, a));
    }

    int markers(const Cluster &c) const {
        return marked
                   ? int(std::count_if(c.begin(), c.end(), [&](auto i) { return i.term >= first; }))
                   : 0;
    }
    Weight solve(const Cluster &c, int bare = -1, const topology::Sites *vertices = nullptr) const {
        Weight w;
        auto sites = vertices ? *vertices : cluster_sites(graph, c);
        if (vertices)
            std::sort(sites.begin(), sites.end());
        if (bare >= 0)
            sites.push_back({{}, bare});
        std::vector<Action> q, search;
        std::vector<Placement> placed;
        auto add = [&](const Probe &probe, Cell origin, int marker) {
            q.emplace_back(probe.op, origin, sites);
            // Search a closed path from both ends, including complex probes.
            search.push_back(q.back());
            search.emplace_back(probe.adjoint, origin, sites);
            if (!vertices)
                placed.push_back({probe.id, origin, marker});
            else {
                // Keep the anchor vertex through subtraction. A frozen bond
                // piece on its far end still carries the original cell offset.
                Site start = probe.op.sites.front();
                Site v{origin + start.cell, start.basis};
                auto it = std::find(vertices->begin(), vertices->end(), v);
                if (it == vertices->end())
                    throw std::logic_error("missing moment vertex");
                placed.push_back({probe.id * int(vertices->size()) + int(it - vertices->begin()),
                                  Cell{} - start.cell, marker});
            }
        };
        int count = markers(c);
        if (marked) {
            for (int i = 0; i < count; ++i) {
                auto root = c[c.size() - count + i];
                for (int j : roots[root.term - first])
                    add(sources[j], root.origin, i);
            }
        } else {
            for (const auto &probe : sources)
                for (auto site : sites) {
                    auto start = probe.op.sites.front();
                    Cell origin = site.cell - start.cell;
                    if (start.basis == site.basis && contained(sites, probe.op, origin))
                        add(probe, origin, 0);
                }
        }
        if (q.empty())
            return w;
        int order = bare >= 0 ? 0 : n;
        finite(c, sites, order, search, [&](const Space &s, const auto &h) {
            w.states = s.size();
            w.compact = s.compact;
            Kernel{order, powers, placed, s, q, count, w, include_means}.run(
                h, workspace, limits.max_dense_workspace_bytes);
        });
        return w;
    }

    GroundMoments induced(bool bond, Progress progress) {
        // On spins, centering lets us count visits. A general product
        // instead needs a spanning tree with up to two zero-cost probe edges.
        auto lattice = spin ? topology::spin_lattice(*spin) : LocalGraphs(m).lattice();
        for (auto &q : sources)
            lattice.mark(q.op.sites);
        int changes = bond ? 4 : 2;
        SiteOrder bound;
        if (spin)
            bound = site_order(*spin, limits, n, changes, false);
        int limit = spin ? int(bound.limit) : n + (bond ? 3 : 1);
        topology::Catalogue cat(std::move(lattice), limit, limits, progress);
        out.topologies = cat.nodes.size();
        out.candidates = cat.candidates;
        struct Task {
            std::size_t id;
            Weight w;
            std::exception_ptr error;
            std::size_t children = 0;
            Real residual = 0;
        };
        std::vector<std::optional<Weight>> reduced(cat.nodes.size());
        auto evaluate = [&](Task &t) {
            auto &node = cat.nodes[t.id];
            int width = node.sites.size();
            auto &w = t.w;
            w = solve(spin ? Cluster{} : topology::internal(graph, node.sites), -1, &node.sites);
            Real scale = 0;
            for (auto &[k, row] : w.means)
                scale = std::max(scale, topology::largest(row));
            for (auto &[k, row] : w.pairs)
                scale = std::max(scale, topology::largest(row));
            cat.children(node, [&](const topology::Child &child) {
                ++t.children;
                const auto &sub = reduced[child.index].value();
                int size = child.into.size();
                auto map = [&](int a) { return (a / size) * width + child.into.at(a % size); };
                auto minus = [&](auto &table, auto key, const Row &row) {
                    auto &dest = table.try_emplace(key, n + 1).first->second;
                    for (int i = 0; i <= n; ++i)
                        dest[i] -= row[i];
                };
                for (auto &[k, row] : sub.means)
                    minus(w.means, map(k), row);
                for (auto &[k, row] : sub.pairs)
                    minus(w.pairs,
                          Key{k.first, {map(k.second.a), map(k.second.b), k.second.displacement}},
                          row);
            });
            auto clean = [&](auto &table, int marks) {
                int low = 0;
                if (spin) {
                    while (low <= n && bound.sites(low, marks) < node.sites.size())
                        ++low;
                } else
                    low = std::max(0, width - 1 - (bond ? marks / 2 : 0));
                for (auto &[k, row] : table)
                    t.residual = std::max(t.residual, topology::forbid_powers(row, low, scale));
                std::erase_if(table, [](const auto &entry) {
                    return std::all_of(entry.second.begin(), entry.second.end(),
                                       [](auto v) { return v == Complex{}; });
                });
            };
            clean(w.means, changes / 2);
            clean(w.pairs, changes);
        };
        auto emit = [&](Task &t, std::size_t id) {
            auto &node = cat.nodes[id];
            int width = node.sites.size();
            auto &w = t.w;
            out.solves += w.states != 0;
            out.compact += w.compact;
            out.states = std::max(out.states, w.states);
            out.residual = std::max(out.residual, t.residual);
            out.subtractions += t.children;
            cat.visit(node, [&](const topology::Sites &sites) {
                ++out.embeddings;
                for (auto &[a, row] : w.means)
                    for (int j = 0; j <= n; ++j)
                        out.means[a / width][j] += row[j];
                for (auto &[k, row] : w.pairs) {
                    auto &[power, key] = k;
                    auto d =
                        sites[key.b % width].cell - sites[key.a % width].cell + key.displacement;
                    HoppingKey dest{key.a / width, key.b / width, d};
                    auto &target = out.moments.at(power).try_emplace(dest, n + 1).first->second;
                    for (int j = 0; j <= n; ++j)
                        target[j] += row[j];
                }
            });
            if (width < limit) {
                cat.charge(512 +
                           (w.means.size() + w.pairs.size()) * (128 + (n + 1) * sizeof(Complex)));
                reduced[id] = std::move(w);
            }
        };
        topology::execute<Task>(
            cat, limits, [](std::size_t i) { return Task{i, {}, {}}; }, evaluate, emit);
        out.workers = cat.workers;
        out.workspace = workspace.peak();
        return std::move(out);
    }

    GroundMoments run(Progress progress) {
        bool bond = std::any_of(sources.begin(), sources.end(),
                                [](auto &s) { return s.op.sites.size() == 2; });
        if (limits.abstract_graphs)
            return induced(bond, std::move(progress));
        marked = !limits.site_clusters && (bond || (spin && spin->ising));
        if (marked) {
            // Zero-cost roots are essential when a probe is coupled to the
            // perturbations by a diagonal Ising interaction alone.
            std::map<std::vector<Site>, int> seen;
            for (int k = 0; k < int(sources.size()); ++k) {
                auto &sites = sources[k].op.sites;
                auto [it, fresh] = seen.try_emplace(sites, roots.size());
                if (fresh) {
                    graph.terms.push_back({-1, sites, {}, {}});
                    roots.emplace_back();
                }
                roots[it->second].push_back(k);
            }
        }
        auto enumeration = limits;
        enumeration.selection_rules = false;
        auto allowed = [&](const Cluster &c) {
            int r = markers(c);
            return r <= 2 && int(c.size()) - r <= n;
        };
        int extra = limits.site_clusters ? (bond ? 2 : 1) : (marked ? 2 : 0);
        const auto bound =
            limits.site_clusters ? site_order(*spin, limits, n, 2 * extra, false) : SiteOrder{};
        const auto maximum = limits.site_clusters ? bound.limit : n + extra;
        auto clusters =
            enumerate_clusters(graph, maximum, enumeration, progress, true, false, nullptr,
                               limits.site_clusters ? ClusterFilter{} : ClusterFilter(allowed),
                               {.concurrent_filter = true});
        if (marked)
            std::erase_if(clusters, [&](auto &c) { return !markers(c); });
        std::map<Cluster, Weight> previous;
        glc::detail::inventory_budget storage{limits.max_support_workspace_bytes};
        storage.clusters(clusters);
        auto publish = [&](const Weight &w) {
            out.solves += w.states != 0;
            out.compact += w.compact;
            out.states = std::max(out.states, w.states);
            for (auto &[i, row] : w.means)
                for (std::size_t j = 0; j < row.size(); ++j)
                    out.means.at(i)[j] += row[j];
            for (auto &[key, row] : w.pairs) {
                auto &dest = out.moments.at(key.first).try_emplace(key.second, n + 1).first->second;
                for (std::size_t j = 0; j < row.size(); ++j)
                    dest[j] += row[j];
            }
        };
        if (!marked && !limits.site_clusters)
            for (int i = 0; i < int(m.frames.size()); ++i)
                publish(solve({}, i));

        auto reduce = [&](const Cluster &c, Weight &w) {
            int r = markers(c);
            auto subtract = [&](Cluster sub) {
                if (markers(sub) != r)
                    return;
                auto it = previous.find(canonicalize(graph, std::move(sub)).terms);
                if (it != previous.end())
                    w.subtract(it->second);
            };
            children(c, subtract);
            // Every selected perturbation must occur. On induced sites count
            // two changes per active vertex, allowing both probe insertions.
            auto clear = [&](auto &rows, int changes) {
                int minimum = 0;
                while (minimum <= n &&
                       (limits.site_clusters ? bound.sites(minimum, changes) < c.size()
                                             : minimum < int(c.size()) - r))
                    ++minimum;
                for (auto &[key, row] : rows)
                    for (int j = 0; j < minimum; ++j) {
                        // The independent onsite pass adds the isolated-site
                        // constant separately, outside the interaction lattice.
                        if (j || marked || limits.site_clusters)
                            out.residual = std::max(out.residual, std::abs(row[j]));
                        row[j] = 0;
                    }
            };
            clear(w.means, bond ? 2 : 1);
            clear(w.pairs, bond ? 4 : 2);
        };
        batches<Weight>(
            clusters, [&](const Cluster &c) { return solve(c); },
            [&](const Cluster &c, Weight &w, int workers) {
                out.workers = std::max(out.workers, workers);
                reduce(c, w);
                publish(w);
                if (c.size() < clusters.back().size()) {
                    storage.key(previous, c);
                    storage.payload(w.means);
                    storage.payload(w.pairs);
                    previous.emplace(c, std::move(w));
                }
            });
        out.workspace = workspace.peak();
        return std::move(out);
    }
};
} // namespace

CompiledModel spin_product(const Prepared &p) {
    CompiledModel cm;
    for (auto &a : p.onsite) {
        cm.model.sites.emplace_back().h0 = a;
        cm.frames.emplace_back().energies = a.diagonal();
    }
    for (auto &term : p.terms)
        if (!term.h.isZero(0))
            cm.terms.push_back(factor(p, term.sites, term.h));
    return cm;
}

GroundMoments ground_moments(const Model &model, const Reference &ref, std::size_t n,
                             const std::vector<Observable> &ops, const std::vector<int> &powers,
                             Limits limits, Progress progress, bool include_means) {
    auto p = prepare_zero_temperature(model, {}, ref);
    if (limits.site_clusters)
        center_site_perturbation(p);
    // Use the common product-state search and sparse assembly. For Ising the
    // full frozen-boundary diagonal replaces the independent level sum.
    auto cm = spin_product(p);
    Driver d(cm, &p, model, n, limits, powers);
    d.include_means = include_means;
    for (auto &op : ops) {
        auto q = prepare_zero_temperature(model, op, ref);
        int ch = d.out.channels.size();
        d.out.channels.push_back(op.name);
        for (int i = 0; i < int(q.q_onsite.size()); ++i)
            if (!q.q_onsite[i].isZero(0))
                d.spin_source(ch, "spin_" + std::to_string(i), model.atoms[i].position, {{{}, i}},
                              q.q_onsite[i]);
        for (int i = 0; i < int(q.q_bonds.size()); ++i)
            if (!q.q_bonds[i].isZero(0)) {
                auto &b = model.bonds[i];
                Vec3 pos = model.atoms[b.a].position + model.atoms[b.b].position;
                for (int j = 0; j < 3; ++j)
                    pos[j] += b.displacement[j];
                d.spin_source(ch, "bond_" + std::to_string(i), pos / 2,
                              {{{}, b.a}, {b.displacement, b.b}}, q.q_bonds[i]);
            }
    }
    return d.run(std::move(progress));
}

GroundMoments ground_moments(const CompiledModel &cm, std::size_t n,
                             const std::vector<LocalProbe> &ops, const std::vector<int> &powers,
                             Limits limits, Progress progress, bool include_means) {
    auto geometry = cm.geometry();
    Driver d(cm, nullptr, geometry, n, limits, powers);
    d.include_means = include_means;
    for (auto &op : ops) {
        if (op.components.empty())
            throw std::invalid_argument("empty local frequency probe");
        int ch = d.out.channels.size();
        d.out.channels.push_back(op.name);
        for (auto &component : op.components) {
            auto q = rotate_component(cm, component, geometry.dimension, false);
            Complex vacuum{};
            for (auto [row, value] : q.column(0))
                if (row == 0)
                    vacuum = value;
            int id = d.component(ch, component.id, component.position, vacuum);
            if (vacuum != Complex{}) {
                Factor term{-vacuum, Matrix::Identity(q.left_dimension(), q.left_dimension()), {}};
                if (q.sites.size() == 2) {
                    int r = q.factors.front().right.rows();
                    term.right = Matrix::Identity(r, r);
                }
                q.factors.push_back(std::move(term));
            }
            d.insert(id, std::move(q));
        }
    }
    return d.run(std::move(progress));
}
} // namespace glc::experimental
