#include "thermal_cumulants.hpp"
#include "colored_graph.hpp"
#include "compensated_sum.hpp"
#include "cumulant_tree.hpp"
#include "glc/timing.hpp"
#include "site_measurements.hpp"
#include "thermal_product.hpp"
#include <atomic>
#include <bit>
#include <exception>
#include <unordered_map>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace {
using Row = std::vector<Real>;
using Table = std::vector<Row>;
using detail::add_compensated;
using GraphMap = std::unordered_map<GraphKey, int, GraphHash>;

// Preserve both directed tensor colors. Vertex equality includes every
// measured local matrix, so graph reuse never exchanges different probes.
struct Colors {
    std::vector<int> site;
    std::map<std::tuple<int, int, Cell>, int> links;
    std::vector<Tensor> tensors{Tensor::Zero()};
    explicit Colors(const Prepared &p, const std::vector<Observable> &ops) {
        const auto &m = *p.model;
        std::map<Row, int> vertices, edges;
        for (int a = 0; a < int(m.atoms.size()); ++a) {
            Row k{Real(m.atoms[a].twice_spin)};
            auto append = [&](const Matrix &x) {
                for (int i = 0; i < x.size(); ++i) {
                    k.push_back(x.data()[i].real());
                    k.push_back(x.data()[i].imag());
                }
            };
            append(p.onsite[a]);
            for (auto &op : ops)
                append(op.onsite[a]);
            site.push_back(vertices.emplace(k, a).first->second);
        }
        auto color = [&](int a, int b, Cell delta, const Tensor &t) {
            Row k(t.data(), t.data() + 9);
            auto [it, inserted] = edges.emplace(k, int(tensors.size()));
            if (inserted)
                tensors.push_back(t);
            links[{a, b, delta}] = it->second;
        };
        for (auto &b : m.bonds)
            if (!b.exchange.isZero(0)) {
                color(b.a, b.b, b.displacement, b.exchange);
                color(b.b, b.a, Cell{} - b.displacement, b.exchange.transpose());
            }
    }
    Graph graph(const Cluster &c) const {
        Graph g;
        int n = c.size();
        g.edges.assign(n, std::vector<int>(n));
        g.adjacency.resize(n);
        for (auto [a, _] : c)
            g.vertices.push_back(site[a]);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (i != j) {
                    auto it = links.find({c[i].term, c[j].term, c[j].origin - c[i].origin});
                    if (it != links.end()) {
                        g.edges[i][j] = it->second;
                        g.adjacency[i] |= 1u << j;
                    }
                }
        return g;
    }
};

struct Job {
    Graph graph;
    Cluster placement;
    std::size_t multiplicity = 0, states = 0, bytes = 0;
    Table weight;
    Real residual = 0;
};

template <class F> void parallel(int count, int threads, F run) {
    std::exception_ptr error;
    std::atomic<bool> failed{};
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) if (threads > 1)
#endif
    for (int i = 0; i < count; i++) {
        if (failed.load(std::memory_order_relaxed))
            continue;
        try {
            run(i);
        } catch (...) {
            if (!failed.exchange(true))
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
}

// A product of local eigenframes makes M diagonal without assuming that
// it commutes with H. The trace then needs only diagonals of powers of H.
struct Frame {
    std::vector<Matrix> onsite, basis;
    std::vector<Row> values;
    Row offsets, energies;
    std::map<std::tuple<int, int, int>, Matrix> pair;
    Frame(const Prepared &p, const Observable &op, const Colors &colors) {
        for (int i = 0; i < int(p.onsite.size()); i++) {
            Matrix m = op.onsite[i];
            Real offset = m.trace().real() / m.rows();
            m.diagonal().array() -= offset;
            offsets.push_back(offset);
            Eigen::SelfAdjointEigenSolver<Matrix> solver(m);
            if (solver.info() != Eigen::Success)
                throw std::runtime_error("cumulant probe eigensystem failed");
            auto &u = basis.emplace_back(solver.eigenvectors());
            auto &v = solver.eigenvalues();
            values.emplace_back(v.data(), v.data() + v.size());
            Matrix h = p.onsite[i];
            energies.push_back(h.trace().real() / h.rows());
            h.diagonal().array() -= energies.back();
            onsite.push_back(u.adjoint() * h * u);
        }
        for (auto &[key, c] : colors.links) {
            auto [x, y, d] = key;
            int a = colors.site[x], b = colors.site[y];
            auto &op = pair[{a, b, c}];
            if (op.size())
                continue;
            auto &u = basis[a], &v = basis[b];
            std::array<Matrix, 3> left, right;
            for (int i = 0; i < 3; ++i) {
                left[i] = u.adjoint() * p.spins[a][i] * u;
                right[i] = v.adjoint() * p.spins[b][i] * v;
            }
            op = exchange_matrix(left, right, colors.tensors[c]);
        }
    }
};

Real factorial(int r) {
    Real f = 1;
    for (int j = 2; j <= r; j++)
        f *= j;
    return f;
}

// Row k is the coefficient of t^k (including 1/k!). Divide by the
// t-independent partition series before taking the formal logarithm.
// This recurrence retains odd moments even if only even orders were asked for.
Table connected(Table z) {
    int K = z.size() - 1, N = z[0].size() - 1;
    Table y(K + 1, Row(N + 1));
    for (int k = 1; k <= K; k++) {
        for (int r = 0; r <= N; r++) {
            for (int j = 1; j <= r; j++)
                z[k][r] -= z[0][j] * z[k][r - j];
            y[k][r] = z[k][r];
            for (int j = 1; j < k; j++)
                for (int i = 0; i <= r; i++)
                    y[k][r] -= Real(j) / k * y[j][i] * z[k - j][r - i];
        }
    }
    for (int r = 1; r <= N; r++) {
        y[0][r] = z[0][r];
        for (int i = 1; i < r; i++)
            y[0][r] -= Real(i) / r * y[0][i] * z[0][r - i];
    }
    return y;
}

Table finite(const Basis &b, const Graph &g, const Frame &f, int N, int K) {
    int d = b.size;
    Matrix h = Matrix::Zero(d, d);
    Row eigen(d);
    Real mean = 0, offset = 0;
    for (int i = 0; i < int(b.sites.size()); ++i) {
        int a = g.vertices[i];
        add_embedded(h, b, {b.sites[i]}, f.onsite[a]);
        mean += f.offsets[a];
        offset += f.energies[a];
        for (int s = 0; s < d; s++)
            eigen[s] += f.values[a][b.digit(s, i)];
        for (int j = 0; j < i; j++)
            if (g.edges[j][i])
                add_embedded(h, b, {b.sites[j], b.sites[i]},
                             f.pair.at({g.vertices[j], a, g.edges[j][i]}));
    }
    // Scalar offsets affect only the first derivatives.
    // Every bond is a product of traceless spins, and the onsite
    // identity terms were removed before the change of basis.
    h = -h;
    Table z(K + 1, Row(N + 1)), error = z;
    auto consume = [&](int r, int s, Real diag) {
        Real term = diag / (d * factorial(r));
        for (int k = 0; k <= K; k++) {
            add_compensated(z[k][r], error[k][r], term);
            term *= eigen[s] / (k + 1);
        }
    };
    for (int s = 0; s < d; s++) {
        consume(0, s, 1);
        consume(1, s, h(s, s).real());
        consume(2, s, h.col(s).squaredNorm());
    }
    if (N >= 3) {
        Sparse sparse = h.sparseView(Real(0), Real(0));
        Matrix next(d, d);
        // Pair successive half powers. Only real parts survive on the
        // diagonal of H^r, including for complex exchange tensors.
        for (int j = 2; 2 * j - 1 <= N; ++j) {
            thermal_detail::advance_power(sparse, h, next);
            for (int s = 0; s < d; s++) {
                consume(2 * j - 1, s, h.col(s).dot(next.col(s)).real());
                if (2 * j <= N)
                    consume(2 * j, s, next.col(s).squaredNorm());
            }
            h.swap(next);
        }
    }
    for (int k = 0; k <= K; k++)
        for (int r = 0; r <= N; r++)
            z[k][r] += error[k][r];
    auto y = connected(std::move(z));
    y[0][0] = std::log(Real(d));
    y[0][1] = -offset;
    y[1][0] = mean;
    return y;
}

bool connected_set(const Graph &g, unsigned mask) {
    unsigned visited = 0, todo = mask & -mask;
    while (todo) {
        unsigned i = std::countr_zero(todo);
        visited |= 1u << i;
        todo = (todo | g.adjacency[i]) & mask & ~visited;
    }
    return visited == mask;
}
// With graph reuse switched off, match each induced subset only by translation.
GraphKey placement_key(const Cluster &c, unsigned mask) {
    Cell origin = c[std::countr_zero(mask)].origin;
    for (unsigned bits = mask; bits; bits &= bits - 1)
        origin = std::min(origin, c[std::countr_zero(bits)].origin);
    GraphKey key;
    for (; mask; mask &= mask - 1) {
        const auto &site = c[std::countr_zero(mask)];
        key.push_back(site.term);
        for (int x : site.origin - origin)
            key.push_back(x);
    }
    return key;
}
GraphKey child_key(const Graph &g, unsigned mask) {
    Graph sub;
    for (unsigned a = mask; a; a &= a - 1) {
        int i = std::countr_zero(a);
        sub.vertices.push_back(g.vertices[i]);
        auto &row = sub.edges.emplace_back();
        for (unsigned b = mask; b; b &= b - 1)
            row.push_back(g.edges[i][std::countr_zero(b)]);
    }
    return canonical_graph(sub).key;
}

void solve(Job &job, const Model &m, const std::vector<Frame> &frames, int N, int K,
           const Limits &limits, const std::vector<int> &orders, const GraphMap &ids,
           const std::vector<Job> &jobs) {
    auto &g = job.graph;
    int n = g.vertices.size();
    std::vector<Site> sites;
    for (int i = 0; i < n; ++i)
        sites.push_back({{i, 0, 0}, g.vertices[i]});
    Basis b(m, sites, limits);
    auto d = std::size_t(b.size);
    auto cap = limits.dense_bytes_per_worker();
    constexpr std::size_t factor = 6 * sizeof(Complex) + 2 * sizeof(int);
    // Include the transient source and beta series even on tiny clusters.
    std::size_t scratch =
        3 * (K + 1) * (sizeof(Row) + (N + 1) * sizeof(Real)) +
        (orders.size() * frames.size() + 1) * (sizeof(Row) + (N + 1) * sizeof(Real));
    if (cap < scratch || d > (cap - scratch) / factor / d)
        throw std::length_error("cumulants exceed max_local_workspace_bytes");
    job.bytes = factor * d * d + scratch;
    job.states = d;
    for (auto &f : frames) {
        auto y = finite(b, g, f, N, K);
        if (job.weight.empty())
            job.weight.push_back(std::move(y[0]));
        for (int k : orders) {
            for (auto &x : y[k])
                x *= factorial(k);
            job.weight.push_back(std::move(y[k]));
        }
    }
    // Each connected induced subset contributes, including isomorphic copies.
    const unsigned all = (1u << n) - 1;
    Table error(job.weight.size(), Row(N + 1));
    for (unsigned mask = 1; mask < all; mask++)
        if (connected_set(g, mask)) {
            auto &w = jobs[ids.at(limits.thermal_graphs ? child_key(g, mask)
                                                        : placement_key(job.placement, mask))]
                          .weight;
            for (std::size_t k = 0; k < w.size(); k++)
                for (int r = std::popcount(mask) - 1; r <= N; r++)
                    add_compensated(job.weight[k][r], error[k][r], -w[k][r]);
        }
    for (int k = 0; k < int(job.weight.size()); k++)
        for (int r = 0; r <= N; r++) {
            auto &x = job.weight[k][r];
            x += error[k][r];
            if (!std::isfinite(x))
                throw std::overflow_error("nonfinite equal-time cumulant");
            if (r < n - 1) {
                job.residual = std::max(job.residual, std::abs(x));
                x = 0;
            }
        }
}
} // namespace
// Check the common spin/probe storage before the probe parser allocates
// its zero matrices on bonds. Include both orientations of each rotated link.
std::size_t check_cumulant_storage(const Model &m, std::size_t probes, const Limits &limits) {
    m.validate();
    std::size_t budget = limits.max_support_workspace_bytes;
    auto reserve = [&](std::size_t d, std::size_t copies) {
        const auto bytes = sizeof(Matrix) + 64 + d * d * sizeof(Complex);
        if (copies > budget / bytes)
            throw std::length_error("cumulant model exceeds max_support_workspace_bytes");
        budget -= bytes * copies;
    };
    for (auto &a : m.atoms)
        reserve(a.twice_spin + 1, 12 + 6 * probes);
    for (auto &b : m.bonds)
        reserve((m.atoms[b.a].twice_spin + 1) * (m.atoms[b.b].twice_spin + 1), 3 + 3 * probes);
    return limits.max_support_workspace_bytes - budget;
}

Cumulants thermal_cumulants(const Model &m, int N, const std::vector<Observable> &ops,
                            const std::vector<int> &orders, const Limits &limits,
                            Progress progress) {
    if (N < 2 || N > 19)
        throw std::invalid_argument("cumulants require thermal orders 2 through 19");
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("invalid cumulant threads");
    if (ops.empty() || orders.empty() ||
        std::any_of(orders.begin(), orders.end(), [](int k) { return k < 1 || k > 32; }))
        throw std::invalid_argument("invalid cumulant probes or orders");
    int K = *std::max_element(orders.begin(), orders.end());
    auto start = Clock::now();
    const auto storage = check_cumulant_storage(m, ops.size(), limits);
    for (const auto &probe : ops) {
        if (!probe.enabled || probe.onsite.size() != m.atoms.size() ||
            std::any_of(probe.bonds.begin(), probe.bonds.end(),
                        [](const Matrix &b) { return !b.isZero(0); }))
            throw std::invalid_argument("cumulants require an onsite sum");
        probe.validate(m);
    }
    Prepared p;
    p.model = &m;
    for (std::size_t i = 0; i < m.atoms.size(); i++) {
        p.spins.push_back(spin_matrices(m.atoms[i].twice_spin));
        p.onsite.push_back(onsite_hamiltonian(m, i));
    }
    Colors colors(p, ops);
    auto inventory = site_inventory(p);
    for (std::size_t j = 0; j < m.bonds.size(); ++j)
        inventory.diagonal_links[j] = !m.bonds[j].exchange.isZero(0);
    Limits gen = limits;
    gen.site_clusters = true;
    gen.selection_rules = false;
    std::size_t cap = limits.max_support_workspace_bytes - storage;
    gen.max_clusters = std::min(gen.max_clusters, cap / (160 + (N + 1) * sizeof(Instance)));
    if (!gen.max_clusters)
        throw std::length_error("cumulant inventory exceeds max_support_workspace_bytes");
    auto clusters = enumerate_clusters(inventory, N + 1, gen, progress, true);
    Cumulants result;
    result.clusters = clusters.size();
    result.placements.resize(N + 1);
    result.unique.resize(N + 1);
    std::vector<Job> jobs;
    GraphMap ids;
    const std::size_t width = 1 + ops.size() * orders.size();
    std::vector<int> begin{0};
    std::size_t pos = 0, charged = clusters.size() * (64 + (N + 1) * sizeof(Instance));
    for (int n = 1; n <= N + 1; n++) {
        std::size_t first = pos;
        while (pos < clusters.size() && int(clusters[pos].size()) == n)
            pos++;
        result.placements[n - 1] = pos - first;
        constexpr int chunk = 4096;
        for (std::size_t i = first; i < pos; i += chunk) {
            std::vector<GraphKey> keys(std::min<std::size_t>(chunk, pos - i));
            parallel(keys.size(), limits.threads, [&](int j) {
                const auto &placement = clusters[i + j];
                keys[j] = limits.thermal_graphs ? canonical_graph(colors.graph(placement)).key
                                                : placement_key(placement, (1u << n) - 1);
            });
            for (std::size_t j = 0; j < keys.size(); ++j) {
                auto [it, fresh] = ids.try_emplace(std::move(keys[j]), jobs.size());
                if (fresh) {
                    charged +=
                        512 + 48 * n + 12 * n * n + (sizeof(Row) + (N + 1) * sizeof(Real)) * width;
                    if (charged > cap)
                        throw std::length_error(
                            "cumulant graphs exceed max_support_workspace_bytes");
                    jobs.emplace_back().graph = colors.graph(clusters[i + j]);
                    if (!limits.thermal_graphs)
                        jobs.back().placement = clusters[i + j];
                    ++result.unique[n - 1];
                }
                ++jobs[it->second].multiplicity;
            }
        }
        begin.push_back(jobs.size());
    }
    result.graphs = jobs.size();
    clusters.clear();
    clusters.shrink_to_fit();
    result.enumeration_seconds = seconds_since(start);
    start = Clock::now();
    Table sum(width, Row(N + 1)), error = sum;
    std::vector<Frame> frames;
    for (auto &q : ops)
        frames.emplace_back(p, q, colors);
    // The top connected coefficient of an (N+1)-site support consists
    // entirely of spanning trees. All lower layers use full finite traces.
    // On very dense supports the spanning-tree count can dwarf a single
    // finite trace. Bound the number of candidate edge subsets per graph.
    const bool trees = limits.selection_rules && N <= 10 &&
                       std::none_of(jobs.begin() + begin[N], jobs.end(), [N](const Job &job) {
                           int twice_edges = 0;
                           for (auto neighbors : job.graph.adjacency)
                               twice_edges += std::popcount(neighbors);
                           return twice_edges > 2 * (N + 10);
                       });
    for (int n = 1; n <= N + 1 - int(trees); ++n) {
        int first = begin[n - 1], last = begin[n];
        parallel(last - first, limits.threads, [&](int i) {
            solve(jobs[first + i], m, frames, N, K, limits, orders, ids, jobs);
        });
        for (int i = first; i < last; ++i) {
            const auto &job = jobs[i];
            result.states = std::max(result.states, job.states);
            result.bytes = std::max(result.bytes, job.bytes);
            result.cancelled = std::max(result.cancelled, job.residual);
            ++result.traces;
            for (std::size_t k = 0; k < width; k++)
                for (int r = n - 1; r <= N; r++)
                    add_compensated(sum[k][r], error[k][r],
                                    Real(job.multiplicity) * job.weight[k][r]);
        }
    }
    if (trees && begin[N] < int(jobs.size())) {
        cumulant_detail::Trees top(N, K, colors.tensors, cap - charged,
                                   limits.dense_bytes_per_worker());
        for (int i = begin[N]; i < int(jobs.size()); ++i)
            top.insert(jobs[i].graph, jobs[i].multiplicity);
        result.trees = top.count();
        result.branches = top.branches();
        int index = 1;
        for (const auto &probe : ops) {
            auto row = top.evaluate(p, probe);
            for (int k : orders) {
                add_compensated(sum[index][N], error[index][N], factorial(k) * row[k]);
                ++index;
            }
        }
    }
    auto finish = [&](int i) {
        Series s(N);
        for (int r = 0; r <= N; r++) {
            s.c[r] = sum[i][r] + error[i][r];
            if (!std::isfinite(s.c[r]))
                throw std::overflow_error("nonfinite cumulant");
        }
        return s;
    };
    result.log_partition = finish(0);
    int index = 1;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        auto &row = result.series.emplace_back();
        for (std::size_t j = 0; j < orders.size(); ++j)
            row.push_back(finish(index++));
    }
    result.solve_seconds = seconds_since(start);
    return result;
}
} // namespace glc
