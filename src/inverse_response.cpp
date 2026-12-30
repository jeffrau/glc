#include "inverse_response.hpp"
#ifndef GLC_QUAD
#include "compensated_sum.hpp"
#include "local_bridge.hpp"
#include "local_graphs.hpp"
#include "local_subsets.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <tuple>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc::local_detail {
namespace {
void require(bool test, const std::string &why) {
    if (!test)
        throw std::invalid_argument("inverse_response: " + why);
}

// Do the small local certificate in exact arithmetic on the represented inputs.
// In particular a very weak symmetry-breaking product must never be rounded
// away when summing the factors on an edge.
using Q = boost::multiprecision::cpp_rational;
struct Scalar {
    Q re, im;
    Scalar() = default;
    explicit Scalar(Complex v) : re(v.real()), im(v.imag()) {}
    Scalar(Q r, Q i) : re(std::move(r)), im(std::move(i)) {}
    void operator+=(const Scalar &v) {
        re += v.re;
        im += v.im;
    }
    Scalar operator*(const Scalar &v) const {
        return {re * v.re - im * v.im, re * v.im + im * v.re};
    }
    bool zero() const {
        return re == 0 && im == 0;
    }
};
using Operator = std::map<std::pair<int, int>, Scalar>;
Real number(const Q &x) {
    Real y = x.convert_to<Real>();
    require(std::isfinite(y) && (y != 0 || x == 0), "local matrix element outside floating range");
    return y;
}

// Identity for diagonal local systems. A real symmetric matrix with equal
// diagonals on mirror pairs also admits an exact even/odd frame. This includes
// the Cartesian triplets of an exchange dimer. Normalizations cancel in U* A U.
struct Frame {
    int d;
    bool paired = false;
    int imaginary = -1;
    std::vector<int> order;
    explicit Frame(int dim) : d(dim), order(dim) {
        std::iota(order.begin(), order.end(), 0);
    }
    Operator rotate(const Matrix &a) const {
        require(a.allFinite() && a.rows() == d && a.cols() == d, "invalid block operator");
        Operator op;
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                int x = order[i], y = order[j];
                Scalar z(a(x, y));
                if (paired) {
                    int u = d - 1 - x, v = d - 1 - y;
                    Scalar l(x < u ? 1 : -1, 0), r(y < v ? 1 : -1, 0);
                    z += l * Scalar(a(u, y));
                    z += r * Scalar(a(x, v));
                    z += l * r * Scalar(a(u, v));
                    z.re /= 2;
                    z.im /= 2;
                }
                if (i == imaginary)
                    z = Scalar(0, -1) * z;
                if (j == imaginary)
                    z = Scalar(0, 1) * z;
                if (!z.zero())
                    op[{i, j}] = std::move(z);
            }
        return op;
    }
};

struct Move {
    int left, right;
    Real value;
};
struct Channel {
    int d, target;
    Real ground, gap, amplitude2;
    std::vector<Real> cost;
    std::vector<unsigned> charge;
    std::vector<std::vector<std::vector<Move>>> moves;
};

// Quotient the independent sign of each excited level by the relations
// imposed by all nonzero transitions. A nonzero class has an odd character.
struct Characters {
    std::array<unsigned, 32> pivot{};
    unsigned reduce(unsigned x) const {
        for (int k = int(std::bit_width(x)) - 1; k >= 0; --k)
            if (x & (1u << k))
                x ^= pivot[k];
        return x;
    }
    void constrain(unsigned x) {
        if (auto y = reduce(x))
            pivot[std::bit_width(y) - 1] = y;
    }
};
unsigned label(int i) {
    return i ? 1u << (i - 1) : 0;
}

Channel certify(const CompiledModel &m, const LocalProbe &probe, bool pole, std::size_t budget) {
    require(!m.thermal && m.model.sites.size() == 1, "requires one block per translation cell");
    const auto &s = m.model.sites.front();
    const int d = s.dimension();
    require(d <= 16, "local dimension exceeds the certificate limit of 16");
    require(!s.v.size() || s.v.isZero(0), "weak onsite operators are unsupported");
    Frame f(d);
    auto h = f.rotate(s.h0);
    if (std::any_of(h.begin(), h.end(), [](auto &v) { return v.first.first != v.first.second; })) {
        require(d % 2 == 0, "no exact local energy frame");
        f.paired = true;
        h = f.rotate(s.h0);
    }
    std::vector<Q> levels(d);
    for (auto &[ij, z] : h) {
        require(ij.first == ij.second && z.im == 0,
                "no exact diagonal or mirror-pair energy frame");
        levels[ij.first] = z.re;
    }
    std::stable_sort(f.order.begin(), f.order.end(),
                     [&](int i, int j) { return levels[i] < levels[j]; });
    Operator a;
    for (auto &c : probe.components) {
        require(c.op.sites.size() == 1 && c.op.sites.front() == Site{}, "requires an onsite probe");
        for (auto &factor : c.op.factors)
            for (auto &[ij, z] : f.rotate(factor.left.dense()))
                a[ij] += Scalar(factor.c) * z;
    }
    std::erase_if(a, [](auto &v) { return v.second.zero(); });
    require(a.size() == 2 && a.begin()->first.first == 0,
            "probe must connect the vacuum to exactly one level");
    const int t = a.begin()->first.second;
    auto z = a.begin()->second;
    require(t > 0 && a.contains({t, 0}) && a.at({t, 0}).re == z.re && a.at({t, 0}).im == -z.im &&
                (z.re == 0 || z.im == 0),
            "probe requires a single Hermitian real or imaginary transition");
    if (z.im != 0)
        f.imaginary = t;
    auto e0 = levels[f.order[0]];
    Q gap = levels[f.order[t]] - e0;
    require(gap > 0 && levels[f.order[1]] > e0, "requires a unique reference vacuum");
    Channel out{d, t, number(e0), number(gap), number(z.re * z.re + z.im * z.im), {}, {}, {}};
    for (int i : f.order)
        out.cost.push_back(number((levels[i] - e0) / gap));
    std::map<Cell, Operator> interactions;
    std::size_t entries = 0;
    for (auto &p : m.model.products) {
        require(p.delta != Cell{}, "onsite products are unsupported");
        Cell delta = p.delta;
        bool reverse = delta < Cell{};
        if (reverse)
            delta = Cell{} - delta;
        auto &edge = interactions[delta];
        auto left = f.rotate(s.named(reverse ? p.right : p.left).dense());
        auto right = f.rotate(s.named(reverse ? p.left : p.right).dense());
        Scalar scale(p.coefficient);
        for (auto &[ac, l] : left)
            for (auto &[bd, r] : right) {
                auto [it, fresh] =
                    edge.try_emplace({ac.first * d + bd.first, ac.second * d + bd.second});
                if (fresh && ++entries > budget / 512)
                    throw std::length_error(
                        "inverse_response: bond certificate exceeds max_support_workspace_bytes");
                it->second += scale * l * r;
            }
    }
    Characters group;
    for (auto &[delta, edge] : interactions) {
        std::erase_if(edge, [](auto &v) { return v.second.zero(); });
        for (auto &[ij, x] : edge) {
            auto [i, j] = ij;
            require(x.im == 0 && edge.contains({j, i}) && edge.at({j, i}).re == x.re,
                    "interaction must be real symmetric in the response frame");
            group.constrain(label(i / d) ^ label(j / d) ^ label(i % d) ^ label(j % d));
        }
    }
    for (int i = 0; i < d; ++i)
        out.charge.push_back(group.reduce(label(i)));
    unsigned active = out.charge[t];
    require(active != 0, "probe lacks a conserved odd character");
    if (pole) {
        require(2 * out.cost[1] > 1 + 1e-13L, "pole may resonate with several local excitations");
        for (int i = 1; i < d; ++i)
            if (i != t && out.charge[i] == active)
                require(std::abs(out.cost[i] - 1) > 1e-13L,
                        "pole is not isolated in the selected channel");
    }
    for (auto &op : m.terms) {
        require(op.sites.size() == 2, "only interblock perturbations are supported");
        auto &edge = interactions.at(op.sites.back().cell);
        auto &columns = out.moves.emplace_back(d * d);
        // At a bridge used once, same-side derivatives vanish if every
        // endpoint is odd. The cross derivative is -chi_L J chi_R only if
        // the part in the probe character is exactly J X (x) X.
        int count = 0;
        for (auto &[ij, x] : edge) {
            auto [i, j] = ij;
            unsigned q = out.charge[i / d] ^ out.charge[j / d];
            require(q != 0, "cannot certify vanishing one-point functions at a bridge");
            if (q == active) {
                auto flips = [&](int u, int v) { return (u == 0 && v == t) || (u == t && v == 0); };
                require(flips(i / d, j / d) && flips(i % d, j % d) &&
                            edge.contains({0, t * d + t}) && x.re == edge.at({0, t * d + t}).re,
                        "probe channel is not closed across a bridge");
                ++count;
            }
            columns[j].push_back({i / d - j / d, i % d - j % d, number(x.re / gap)});
        }
        require(count == 0 || count == 4, "incomplete bridge in the probe channel");
    }
    return out;
}

struct Link {
    int a, b, term;
};
struct Support {
    Cluster cluster;
    std::vector<Link> edges;
    std::vector<int> signs;
    std::int64_t weight = 0;
};
void subtract(std::int64_t &x, std::int64_t y) {
    if ((y > 0 && x < std::numeric_limits<std::int64_t>::min() + y) ||
        (y < 0 && x > std::numeric_limits<std::int64_t>::max() + y))
        throw std::overflow_error("inverse_response: graph multiplicity overflow");
    x -= y;
}

// The parity of the displacement on each directed edge fixes all signs up
// to an irrelevant simultaneous flip. Include it in the bond color, together
// with the complete oriented interaction in the certified frame.
std::vector<Support> supports(const CompiledModel &m, const Channel &channel, int n,
                              const StaticRequest<LocalProbe> &req, Progress progress,
                              InverseResult &r) {
    const auto &limits = req.limits;
    auto geometry = m.geometry();
    Prepared p;
    p.model = &geometry;
    int d = channel.d;
    std::map<std::vector<std::tuple<int, int, Real>>, int> palette;
    std::vector<std::array<int, 2>> colors;
    for (int t = 0; t < int(m.terms.size()); ++t) {
        auto &sites = m.terms[t].sites;
        p.terms.push_back({-1, sites, {}, {}});
        auto &edge = colors.emplace_back();
        for (int rev = 0; rev <= 1; ++rev) {
            auto orient = [&](int i) { return rev ? i % d * d + i / d : i; };
            std::vector<std::tuple<int, int, Real>> key;
            for (int j = 0; j < d * d; ++j)
                for (auto x : channel.moves[t][j])
                    key.emplace_back(orient(j + x.left * d + x.right), orient(j), x.value);
            std::sort(key.begin(), key.end());
            int color = palette.try_emplace(std::move(key), int(palette.size()) + 1).first->second;
            edge[rev] = 2 * color + sign_bit(req.parity, sites.back().cell);
        }
    }
    auto &stats = r.response;
    auto opts = limits;
    opts.selection_rules = false;
    ClusterFilter filter;
    bool prune = limits.selection_rules && n > 1;
    if (prune)
        filter = [&](const Cluster &c) {
            return leaves_possible(p, c, n, 0, stats.rejected_extensions, true);
        };
    int depth = prune && lifted_forest(m) ? n / 2 : n;
    auto clusters =
        limits.abstract_graphs
            ? std::vector<Cluster>{}
            : enumerate_clusters(p, depth, opts, progress, true, false, nullptr, filter,
                                 {.concurrent_filter = true, .stats = &stats.enumeration});
    if (prune)
        stats.pruned_bridges = prune_bridges(clusters, p, n, false);
    r.supports = clusters.size();
    auto describe = [&](const Cluster &c, Support *dest) {
        auto sites = cluster_sites(p, c);
        int size = int(sites.size());
        Graph graph{std::vector<int>(size),
                    std::vector<std::vector<int>>(size, std::vector<int>(size)),
                    {}};
        GraphKey key;
        if (dest)
            for (auto &s : sites)
                dest->signs.push_back(sign_bit(req.parity, s.cell) ? -1 : 1);
        for (auto &entry : c) {
            auto index = [&](Site s) {
                s.cell = s.cell + entry.origin;
                return int(std::lower_bound(sites.begin(), sites.end(), s) - sites.begin());
            };
            int t = entry.term, a = index(p.terms[t].sites.front()),
                b = index(p.terms[t].sites.back());
            graph.edges[a][b] = colors[t][0];
            graph.edges[b][a] = colors[t][1];
            if (dest)
                dest->edges.push_back({a, b, t});
            if (!limits.high_field_graphs) {
                key.push_back(t);
                for (int x : entry.origin)
                    key.push_back(x);
            }
        }
        return limits.high_field_graphs ? canonical_graph(graph).key : key;
    };
    std::map<GraphKey, std::size_t> index;
    std::vector<Support> jobs;
    auto bytes = limits.max_support_workspace_bytes;
    auto debit = [&](std::size_t b) {
        if (b > bytes)
            throw std::length_error(
                "inverse_response: graph index exceeds max_support_workspace_bytes");
        bytes -= b;
    };
    auto accumulate = [&](const Cluster &c, std::int64_t multiplicity) {
        auto key = describe(c, nullptr);
        auto [it, fresh] = index.try_emplace(key, jobs.size());
        if (fresh) {
            if (jobs.size() >= limits.cluster_limit())
                throw std::length_error("inverse_response exceeds max_clusters");
            debit(512 + key.size() * sizeof(int) + c.size() * 96);
            auto &job = jobs.emplace_back();
            job.cluster = c;
            describe(c, &job);
        }
        subtract(jobs[it->second].weight, -multiplicity);
    };
    if (limits.abstract_graphs) {
        require(limits.high_field_graphs, "abstract_graphs needs local graphs");
        topology::Lattice lattice({0});
        for (int t = 0; t < int(m.terms.size()); ++t) {
            auto &v = m.terms[t].sites;
            lattice.link(0, 0, v[1].cell - v[0].cell, colors[t][0], colors[t][1]);
        }
        const int size = prune ? std::min(depth + 1, n) : depth + 1;
        topology::Catalogue cat(std::move(lattice), size, limits, progress);
        stats.enumeration.candidates = cat.candidates;
        stats.enumeration.accepted = cat.nodes.size();
        bytes = cat.available();
        // Each embedded bond support has exactly one induced vertex hull.
        // Enumerate its connected spanning edge subsets on that hull once.
        // This preserves bridge cancellations even on graphs with chords.
        for (auto &node : cat.nodes) {
            std::size_t v = node.sites.size();
            if (v == 1)
                continue;
            auto c = topology::internal(p, node.sites);
            auto adjacency = node.graph.adjacency;
            std::int64_t count = 0;
            auto spanning = [&](auto &&self, std::size_t start) -> void {
                auto minimum = c.size();
                if (prune && c.size() <= 32) {
                    minimum = bridge_minimum(p, c, false);
                    // A spanning tree must double every bond. A cyclic
                    // subset needs v edges plus a repeat on each current
                    // bridge. Deleting edges cannot remove those bridges.
                    if (std::min(2 * (v - 1), v + minimum - c.size()) > std::size_t(n)) {
                        ++stats.pruned_bridges;
                        return;
                    }
                }
                if (minimum <= std::size_t(n)) {
                    if (!count)
                        cat.visit(node, [&](const auto &) { subtract(count, -1); });
                    accumulate(c, count);
                    stats.abstract_embeddings += count;
                }
                if (c.size() == v - 1)
                    return;
                for (std::size_t i = start; i < c.size(); ++i) {
                    auto edge = c[i];
                    c.erase(c.begin() + i);
                    auto vertex = [&](Site site) {
                        site.cell = site.cell + edge.origin;
                        return std::find(node.sites.begin(), node.sites.end(), site) -
                               node.sites.begin();
                    };
                    auto &ends = p.terms[edge.term].sites;
                    auto a = vertex(ends[0]), b = vertex(ends[1]);
                    adjacency[a] ^= 1u << b;
                    adjacency[b] ^= 1u << a;
                    if (connected((1u << v) - 1, adjacency))
                        self(self, i);
                    adjacency[a] ^= 1u << b;
                    adjacency[b] ^= 1u << a;
                    c.insert(c.begin() + i, edge);
                }
            };
            spanning(spanning, 0);
        }
        r.supports = stats.abstract_embeddings;
        std::stable_sort(jobs.begin(), jobs.end(), [](const Support &a, const Support &b) {
            return a.cluster.size() < b.cluster.size();
        });
        for (std::size_t i = 0; i < jobs.size(); ++i)
            index.at(describe(jobs[i].cluster, nullptr)) = i;
    } else
        for (auto &c : clusters)
            accumulate(c, 1);
    r.topologies = jobs.size();
    stats.graph_hits = r.supports - r.topologies;
    // Apply the transpose of the linked subtraction to the multiplicities,
    // in descending size. A child omitted by the bridge bound has identically
    // zero linked weight through n. Count every embedding of each other child.
    for (std::size_t j = jobs.size(); j-- > 0;) {
        auto &job = jobs[j];
        if (!job.weight)
            continue;
        for (auto child :
             local_children(p, job.cluster, bytes / (64 + sizeof(Instance) * job.cluster.size()),
                            "max_support_workspace_bytes")) {
            if (prune && bridge_minimum(p, child, false) > std::size_t(n))
                continue;
            if (!limits.high_field_graphs)
                child = canonicalize(p, std::move(child)).terms;
            auto i = index.at(describe(child, nullptr));
            if (i >= j)
                throw std::logic_error("inverse_response: invalid subcluster order");
            subtract(jobs[i].weight, job.weight);
            if (limits.abstract_graphs)
                ++stats.abstract_subtractions;
        }
    }
    std::erase_if(jobs, [](auto &job) { return !job.weight; });
    stats.clusters = jobs.size();
    r.support_bytes = limits.max_support_workspace_bytes - bytes;
    return jobs;
}

using Vec = Eigen::Matrix<Real, Eigen::Dynamic, 1>;
using Waves = std::vector<Vec>;
struct Sector {
    std::vector<int> codes;
    std::vector<unsigned char> digits;
    Vec diagonal;
};
struct Basis {
    std::vector<int> stride{1}, back, low;
    Sector gs, response;
    int even, odd;
    // Each entry of the unit transition X maps a response row to a vacuum row.
    std::vector<std::vector<std::pair<int, int>>> insertions;

    Basis(const Channel &a, int n, const Limits &limits, InverseResult &r) {
        auto reserve = [&](std::size_t count, std::size_t bytes) {
            if (count > (limits.max_support_workspace_bytes - r.support_bytes) / bytes)
                throw std::length_error(
                    "inverse_response: state index exceeds max_support_workspace_bytes");
            r.support_bytes += count * bytes;
        };
        for (int i = 0; i < n; ++i) {
            if (stride.back() > std::numeric_limits<int>::max() / a.d)
                throw std::length_error(
                    "inverse_response: full product index exceeds integer range");
            stride.push_back(stride.back() * a.d);
        }
        // Count the two needed sectors by character before allocating any
        // product index, wave history or row-to-row insertion table.
        reserve(stride.back(), sizeof(int));
        const int labels = 1 << (a.d - 1);
        if (std::size_t(labels) * 2 * sizeof(int) > limits.max_support_workspace_bytes)
            throw std::length_error(
                "inverse_response: character counts exceed max_support_workspace_bytes");
        std::vector<int> counts(labels), next(labels);
        counts[0] = 1;
        for (int k = 0; k < n; ++k) {
            std::fill(next.begin(), next.end(), 0);
            for (int i = 0; i < labels; ++i)
                if (counts[i])
                    for (unsigned q : a.charge)
                        next[i ^ q] += counts[i];
            counts.swap(next);
        }
        even = counts[0];
        odd = counts[a.charge[a.target]];
        auto count = std::size_t(std::max(even, odd));
        if (limits.max_states && count > *limits.max_states)
            throw std::length_error("inverse_response: conserved sector exceeds max_states");
        r.response.max_states = std::max(r.response.max_states, count);
        reserve(std::size_t(even) + odd, sizeof(int) + sizeof(Real) + n);
        reserve(odd, n * sizeof(std::pair<int, int>));
    }

    void build(const Channel &a, int n) {
        int full = stride.back();
        back.assign(full, -1);
        unsigned active = a.charge[a.target];
        auto decode = [&](int state) {
            unsigned q = 0;
            for (; state; state /= a.d)
                q ^= a.charge[state % a.d];
            return q;
        };
        auto fill = [&](Sector &s, int size, unsigned charge) {
            s.codes.reserve(size);
            s.digits.reserve(std::size_t(n) * size);
            s.diagonal.resize(size);
            for (int code = 0; code < full; ++code)
                if (decode(code) == charge) {
                    int i = int(s.codes.size());
                    back[code] = i;
                    s.codes.push_back(code);
                    s.diagonal[i] = 0;
                    for (int k = 0, x = code; k < n; ++k, x /= a.d) {
                        s.digits.push_back(x % a.d);
                        s.diagonal[i] += a.cost[x % a.d];
                    }
                }
        };
        fill(gs, even, 0);
        fill(response, odd, active);
        if (std::count(response.diagonal.data(), response.diagonal.data() + odd, Real(1)) < n)
            throw std::logic_error("inverse_response: missing local transition");
        for (int j = 0; j < n; ++j) {
            low.push_back(back[a.target * stride[j]]);
            auto &act = insertions.emplace_back();
            act.reserve(odd);
            for (int i = 0; i < odd; ++i) {
                int x = response.digits[std::size_t(i) * n + j];
                if (x != 0 && x != a.target)
                    continue;
                int c = back[response.codes[i] + (a.target - 2 * x) * stride[j]];
                if (c < 0 || c >= even)
                    throw std::logic_error("inverse_response: insertion escaped sector");
                act.emplace_back(i, c);
            }
        }
    }
};

struct Finite {
    const Channel &a;
    const Support &job;
    const Basis &basis;
    Vec signs, energy, norm;
    Waves psi, minus, plus, field;
    Real value = 0;
    Finite(const Channel &a, const Support &job, const Basis &b, int n)
        : a(a), job(job), basis(b), signs(job.signs.size()), energy(Vec::Zero(n + 1)), norm(n + 1),
          psi(n + 1, Vec::Zero(b.gs.codes.size())),
          minus(n + 1, Vec::Zero(b.response.codes.size())), plus(minus),
          field(n + 1, Vec::Zero(signs.size())) {
        for (int i = 0; i < signs.size(); ++i)
            signs[i] = job.signs[i];
    }
    // Apply the assembled interactions in the sign sector without storing
    // the full finite Hamiltonian.
    void apply(const Sector &s, const Vec &src, Vec &dst, Real scale) const {
        for (int i = 0; i < src.size(); ++i) {
            if (src[i] == 0)
                continue;
            auto *x = s.digits.data() + std::size_t(i) * signs.size();
            for (auto e : job.edges) {
                auto &col = a.moves[e.term][x[e.a] * a.d + x[e.b]];
                for (auto move : col) {
                    int j = basis.back[s.codes[i] + move.left * basis.stride[e.a] +
                                       move.right * basis.stride[e.b]];
                    dst[j] += scale * move.value * src[i];
                }
            }
        }
    }
    void vacuum() {
        psi[0][0] = 1;
        norm[0] = 1;
        for (int k = 1; k < energy.size(); ++k) {
            auto &x = psi[k];
            apply(basis.gs, psi[k - 1], x, 1);
            energy[k] = x[0];
            x[0] = 0;
            for (int j = 1; j < k; ++j)
                x -= energy[j] * psi[k - j];
            for (int i = 1; i < x.size(); ++i)
                x[i] /= -basis.gs.diagonal[i];
            norm[k] = 0;
            for (int j = 0; j <= k; ++j)
                norm[k] += psi[j].dot(psi[k - j]);
        }
    }

    // Solve (H-E +/- w)Y+/- = B f with B_i = X_i |psi>, subject to
    // B^T(Y- + Y+) = <psi|psi> v. The conjugate field is K v. Use the
    // constraint on the one-flip rows, even at the unperturbed pole.
    void step(int k, const Series &w) {
        auto &rm = minus[k], &rp = plus[k];
        rm.setZero();
        rp.setZero();
        Vec b = norm[k] * signs;
        if (k) {
            apply(basis.response, minus[k - 1], rm, -1);
            apply(basis.response, plus[k - 1], rp, -1);
        }
        for (int j = 1; j <= k; ++j) {
            rm += (energy[j] + w.c[j]) * minus[k - j];
            rp += (energy[j] - w.c[j]) * plus[k - j];
            for (int l = 0; l < signs.size(); ++l) {
                Real f = field[k - j][l];
                for (auto [row, col] : basis.insertions[l]) {
                    Real y = psi[j][col];
                    if (y == 0)
                        continue;
                    rm[row] += y * f;
                    rp[row] += y * f;
                    b[l] -= y * (minus[k - j][row] + plus[k - j][row]);
                }
            }
        }
        auto &d = basis.response.diagonal;
        for (int l = 0; l < signs.size(); ++l) {
            int i = basis.low[l];
            Real rhs = rm[i];
            rm[i] = ((1 + w.c[0]) * b[l] + rhs - rp[i]) / 2;
            field[k][l] = (1 - w.c[0]) * rm[i] - rhs;
            rp[i] = b[l] - rm[i];
        }
        for (int i = 0; i < rm.size(); ++i) {
            // Isolation guarantees that at w=1 these are precisely the
            // constrained rows. At w=0 both divisors there equal one.
            if (d[i] == 1)
                continue;
            rm[i] /= d[i] - w.c[0];
            rp[i] /= d[i] + w.c[0];
        }
        value = job.weight * field[k].dot(signs);
    }
    void shift(int k, Real correction) {
        for (int l = 0; l < signs.size(); ++l) {
            int i = basis.low[l];
            minus[k][i] += correction * signs[l] / 2;
            plus[k][i] -= correction * signs[l] / 2;
            field[k][l] -= correction * signs[l];
        }
    }
};

template <class F> void parallel(std::vector<Finite> &finite, int workers, F f) {
    std::vector<std::exception_ptr> errors(finite.size());
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for num_threads(workers) schedule(dynamic) if (workers > 1)
#endif
    for (int j = 0; j < int(finite.size()); ++j) {
        try {
            f(finite[j]);
        } catch (...) {
            errors[j] = std::current_exception();
        }
    }
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
}
} // namespace

InverseResult inverse_response(const CompiledModel &m, int n, const StaticRequest<LocalProbe> &req,
                               bool pole, Progress progress) {
    require(req.A && !req.B && !req.a_power && !req.b_power && req.correlations.empty(),
            "requires a single unscaled field without a contact");
    if (req.wavevector)
        for (int i = 0; i < 3; ++i)
            require(std::remainder((*req.wavevector)[i] * 2, Real(1)) == 0,
                    "pole requires integer or half-integer wavevector");
    require(n >= 0 && n <= 20, "requires order 0 through 20");
    require(m.model.sites.size() == 1, "requires one block per translation cell");
    for (int j = m.model.dimension; j < 3; ++j)
        require(!req.parity[j], "wavevector outside periodic dimensions");
    auto &limits = req.limits;
    InverseResult r;
    auto &stats = r.response;
    auto channel = certify(m, *req.A, pole, limits.max_support_workspace_bytes);
    auto jobs = supports(m, channel, n, req, progress, r);
    std::map<int, Basis> bases;
    std::int64_t singleton = 1;
    stats.workers = std::max(1, int(std::min<std::size_t>(jobs.size(), limits.threads)));
    // The pole is solved order by order on the whole lattice. All histories
    // coexist, with one shared product index per size. Charge the aggregate.
    for (auto &job : jobs) {
        int size = int(job.signs.size());
        for (int i = 0; i < size; ++i)
            subtract(singleton, job.weight);
        auto &b = bases.try_emplace(size, channel, size, limits, r).first->second;
        auto rows = std::size_t(b.even) + 2 * std::size_t(b.odd) + size + 2;
        std::size_t bytes = (n + 2) * (rows * sizeof(Real) + 4 * sizeof(Vec)) + 512;
        if (bytes > req.workspace_bytes - stats.max_workspace)
            throw std::length_error(
                "inverse_response: retained wave histories exceed max_local_workspace_bytes");
        stats.max_workspace += bytes;
    }
    for (auto &[size, b] : bases)
        b.build(channel, size);
    std::vector<Finite> finite;
    finite.reserve(jobs.size());
    for (auto &job : jobs)
        finite.emplace_back(channel, job, bases.at(int(job.signs.size())), n);
    parallel(finite, stats.workers, [](Finite &x) { x.vacuum(); });
    r.energy = Series(n, channel.ground);
    for (int k = 1; k <= n; ++k) {
        Real sum = 0, error = 0;
        for (auto &x : finite)
            detail::add_compensated(sum, error, x.job.weight * x.energy[k]);
        r.energy.c[k] = channel.gap * (sum + error);
    }
    auto evaluate = [&](bool dynamic) {
        Series w(n, dynamic ? 1 : 0), inverse(n);
        for (int k = 0; k <= n; ++k) {
            parallel(finite, stats.workers, [&](Finite &x) { x.step(k, w); });
            Real single = (k == 0);
            for (int j = 0; j <= k; ++j)
                single -= w.c[j] * w.c[k - j];
            Real sum = singleton * single / 2, error = 0;
            for (auto &x : finite)
                detail::add_compensated(sum, error, x.value);
            inverse.c[k] = sum + error;
            if (dynamic && k) {
                // Normalized X and energy units give K0=(1-w²)/2, K0'(1)=-1.
                w.c[k] = inverse.c[k];
                for (auto &x : finite)
                    x.shift(k, w.c[k]);
            }
        }
        if (dynamic)
            r.gap = channel.gap * w;
        else
            stats.second_derivative = (-channel.amplitude2 / channel.gap) * reciprocal(inverse);
    };
    stats.derivative = Series(n);
    evaluate(false);
    if (pole)
        evaluate(true);
    for (auto *s : {&r.energy, &r.gap, &stats.second_derivative})
        for (auto x : s->c)
            if (!std::isfinite(x))
                throw std::overflow_error("inverse_response: nonfinite coefficient");
    return r;
}
} // namespace glc::local_detail
#endif
