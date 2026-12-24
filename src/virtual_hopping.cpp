#include "virtual_hopping.hpp"
#include "exact_dyadic.hpp"
#include "glc/timing.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <complex>
#include <deque>
#include <exception>
#include <limits>
#include <memory_resource>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef GLC_HAVE_OPENMP
#include <omp.h>
#endif

namespace glc {
namespace {
// A certificate on the represented inputs, before any eigensolver or
// numerical cleaning. All directions below are unnormalized. Their only
// irrational factors are inverse square roots of positive rationals.
using Q = boost::multiprecision::cpp_rational;
using Axis = std::array<Q, 3>;
using TensorQ = std::array<Axis, 3>;
Q exact(Real x) {
    detail::ExactDyadic v(x);
    Q q(v.mantissa);
    boost::multiprecision::cpp_int scale = 1;
    scale <<= std::abs(v.exponent);
    if (v.exponent < 0)
        q /= scale;
    else
        q *= scale;
    return q;
}
Real binary(const Q &x) {
    detail::ExactDyadic v;
    v.mantissa = numerator(x);
    v.exponent = -int(boost::multiprecision::msb(denominator(x)));
    return v.rounded();
}
Q dot(const Axis &a, const Axis &b) {
    Q sum{};
    for (int k = 0; k < 3; ++k)
        sum += a[k] * b[k];
    return sum;
}
Axis apply_tensor(const TensorQ &a, const Axis &b) {
    return {dot(a[0], b), dot(a[1], b), dot(a[2], b)};
}
TensorQ multiply(const TensorQ &a, const TensorQ &b) {
    TensorQ r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r[i][j] += a[i][k] * b[k][j];
    return r;
}
struct Direction {
    Axis f;
    Q norm2;
    TensorQ projection{}, cross{};
    explicit Direction(const Axis &field) : f(field), norm2(dot(f, f)) {
        if (norm2 == 0)
            throw std::invalid_argument("virtual requires a nonzero local reference field");
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                projection[i][j] = (i == j ? norm2 : Q{}) - f[i] * f[j];
            cross[(i + 1) % 3][(i + 2) % 3] = -f[i];
            cross[(i + 2) % 3][(i + 1) % 3] = f[i];
        }
    }
};

// Collect sum v/sqrt(d) by square class. A rational square ratio means
// two terms share a radical. Testing each group separately avoids relying
// on cancellation between rounded normalizations.
struct Torque {
    std::vector<std::pair<Q, Axis>> groups;
    void add(Axis v, const Q &d) {
        if (v == Axis{})
            return;
        for (auto &[base, sum] : groups) {
            Q r = base / d;
            const boost::multiprecision::cpp_int a = sqrt(numerator(r)), b = sqrt(denominator(r));
            if (a * a != numerator(r) || b * b != denominator(r))
                continue;
            const Q ratio = Q(a) / Q(b);
            for (int i = 0; i < 3; ++i)
                sum[i] += v[i] * ratio;
            return;
        }
        groups.emplace_back(d, std::move(v));
    }
};

using Transverse = std::array<Complex, 3>;
struct Link {
    Site to;
    Real zz;
    std::vector<Complex> raise;
    Matrix transfer;
};
struct Spin {
    Vec3 axis;
    std::vector<Transverse> flip;
    Real gap, shift;
    std::vector<Link> links;
};

// H_onsite = c - f.S. Include arbitrary Hermitian spin-half onsite matrices
// and diagonal terms linear in S_z for larger spins.
Axis field(const Model &m, const Atom &a) {
    Axis f{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            f[i] += exact(m.mu_b) * exact(a.g(j, i)) * exact(a.field ? (*a.field)[j] : m.field[j]);
    auto &h = a.onsite;
    if (h.size()) {
        const Q z = exact(h(1, 1).real()) - exact(h(0, 0).real());
        for (int i = 0; i < h.rows(); ++i) {
            if (h(i, i).imag() != 0 || exact(h(i, i).real()) != exact(h(0, 0).real()) + i * z)
                throw std::invalid_argument(
                    "virtual requires onsite terms linear in spin plus a scalar");
            for (int j = 0; j < i; ++j)
                if (h(i, j) != std::conj(h(j, i)) || (h.rows() > 2 && h(i, j) != Complex{}))
                    throw std::invalid_argument("unsupported virtual onsite matrix");
        }
        f[2] += z;
        if (h.rows() == 2) {
            f[0] -= 2 * exact(h(0, 1).real());
            f[1] += 2 * exact(h(0, 1).imag());
        }
    }
    return f;
}

std::vector<Spin> prepare(const Model &m, const Reference &ref, GroundResult &out,
                          VirtualStats &stats, int order) {
    const int n = m.atoms.size();
    if (!ref.fields.empty() && int(ref.fields.size()) != n)
        throw std::invalid_argument("virtual requires a reference field on every site");
    std::vector<Direction> dirs;
    std::vector<Torque> torque(n);
    std::vector<Spin> spins(n);
    // Use the same local eigenvector phases as the ordinary hopping solver.
    // No exchange matrix or cleaned transition is needed for this step.
    Model single = m;
    single.bonds.clear();
    auto p = prepare_zero_temperature(single, {}, ref);
    out.energy = Series(order, p.background_energy);
    Real lo = std::numeric_limits<Real>::max(), hi = 0;
    for (int i = 0; i < n; ++i) {
        const auto &a = m.atoms[i];
        Axis physical = field(m, a), f = physical;
        if (!ref.fields.empty())
            for (int k = 0; k < 3; ++k)
                f[k] = exact(ref.fields[i][k]);
        auto &dir = dirs.emplace_back(f);
        auto &s = spins[i];
        Vec3 diff;
        for (int k = 0; k < 3; ++k) {
            s.axis[k] = binary(f[k]);
            diff[k] = binary(physical[k] - f[k]);
        }
        s.gap = s.axis.stableNorm();
        if (!std::isfinite(s.gap) || !(s.gap > 0))
            throw std::invalid_argument("invalid virtual reference gap");
        s.axis /= s.gap;
        lo = std::min(lo, s.gap);
        hi = std::max(hi, s.gap);
        s.shift = diff.dot(s.axis);
        if (order) {
            out.energy.c[1] -= s.shift * a.twice_spin / 2;
            if (!ref.fields.empty() && a.onsite.size())
                out.energy.c[1] +=
                    (a.onsite(0, 0).real() + a.onsite(a.twice_spin, a.twice_spin).real()) / 2;
        }
        for (auto &x : physical)
            x = -x;
        torque[i].add(apply_tensor(dir.projection, physical), 1);
        auto op = spin_matrices(a.twice_spin);
        const auto &u = p.frames[i];
        s.flip.resize(a.twice_spin);
        for (int k = 0; k < 3; ++k) {
            Matrix rotated = u.adjoint() * op[k] * u;
            for (int l = 0; l < a.twice_spin; ++l)
                s.flip[l][k] = rotated(l + 1, l);
        }
        // A huge offset can spoil an otherwise valid numerical frame.
        Matrix z = Matrix::Zero(u.rows(), u.cols());
        for (int k = 0; k < 3; ++k)
            z += s.axis[k] * op[k];
        z = u.adjoint() * z * u;
        for (int l = 0; l < u.rows(); ++l)
            z(l, l) -= Real(a.twice_spin) / 2 - l;
        if (!z.allFinite() || z.norm() > Real(1e-11L) * a.twice_spin)
            throw std::invalid_argument("virtual reference frame lost precision");
    }
    // This bounds the entire eliminated spectrum, including states that
    // are outside the return-distance ball and never materialized.
    stats.gap_margin = 2 * lo - hi;
    if (!(stats.gap_margin > Real(1e-12L) * hi) || !std::isfinite(stats.gap_margin))
        throw std::invalid_argument("virtual cannot exclude resonance: need max gap < 2 min gap");
    for (const auto &b : m.bonds) {
        for (int x : b.displacement)
            if (std::abs((long long)x) > INT_MAX / (4LL * (order + 2)))
                throw std::invalid_argument("virtual displacement exceeds safe cell range");
        for (int reverse = 0; reverse < 2; ++reverse) {
            int i = reverse ? b.b : b.a, j = reverse ? b.a : b.b;
            Tensor t = b.exchange;
            if (reverse)
                t.transposeInPlace();
            TensorQ J;
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l)
                    J[k][l] = exact(t(k, l));
            auto &a = dirs[i], &c = dirs[j];
            // No double raising iff P_i J P_j = -[n_i]x J [n_j]x,
            // with unit axes n and transverse projectors P. Check both
            // the squared identity and its sign, without taking roots.
            auto M = multiply(multiply(a.projection, J), c.projection);
            auto C = multiply(multiply(a.cross, J), c.cross);
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l) {
                    const auto &x = M[k][l], &y = C[k][l];
                    if (x * y > 0 || x * x != y * y * a.norm2 * c.norm2)
                        throw std::invalid_argument("virtual vacuum has pair creation on a bond");
                }
            auto longitudinal = apply_tensor(J, c.f);
            auto force = apply_tensor(a.projection, longitudinal);
            for (auto &x : force)
                x = x * m.atoms[j].twice_spin / 2;
            torque[i].add(force, c.norm2);

            auto &s = spins[i], &v = spins[j];
            Link link;
            link.to = {reverse ? Cell{} - b.displacement : b.displacement, j};
            link.zz = dot(a.f, longitudinal) == 0 ? Real(0) : s.axis.dot(t * v.axis);
            s.shift -= link.zz * m.atoms[j].twice_spin / 2;
            if (order && !reverse)
                out.energy.c[1] += link.zz * m.atoms[i].twice_spin * m.atoms[j].twice_spin / 4;
            // In the centered operator the longitudinal leg is -occupation.
            // Only an already occupied site can create or destroy a neighbor.
            link.raise.resize(v.flip.size());
            link.transfer = Matrix::Zero(s.flip.size(), v.flip.size());
            TensorQ jt{};
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l)
                    jt[k][l] = J[l][k];
            bool assisted = apply_tensor(c.projection, apply_tensor(jt, a.f)) != Axis{};
            bool mobile = M != TensorQ{};
            for (int l = 0; l < int(v.flip.size()); ++l)
                for (int k = 0; k < 3; ++k)
                    for (int r = 0; r < 3; ++r) {
                        Complex term = t(k, r) * v.flip[l][r];
                        if (assisted)
                            link.raise[l] -= s.axis[k] * term;
                        if (mobile)
                            for (int u = 0; u < int(s.flip.size()); ++u)
                                link.transfer(u, l) += std::conj(s.flip[u][k]) * term;
                    }
            s.links.push_back(std::move(link));
        }
    }
    for (int i = 0; i < n; ++i)
        for (const auto &[_, sum] : torque[i].groups)
            if (sum != Axis{})
                throw std::invalid_argument(
                    "virtual vacuum has nonzero transverse torque at site " + std::to_string(i));
    return spins;
}

// Charge actual container allocations, including transient reallocations,
// to separate support and wave budgets shared across workers.
struct Budget final : std::pmr::memory_resource {
    const char *name;
    std::size_t cap;
    std::atomic<std::size_t> live{}, peak{};
    Budget(const char *n, std::size_t bytes) : name(n), cap(bytes) {}
    void *do_allocate(std::size_t n, std::size_t alignment) override {
        auto old = live.load();
        do {
            if (n > cap - old)
                throw std::length_error(std::string("virtual exceeds ") + name);
        } while (!live.compare_exchange_weak(old, old + n));
        auto p = peak.load();
        while (p < old + n && !peak.compare_exchange_weak(p, old + n)) {
        }
        try {
            return std::pmr::new_delete_resource()->allocate(n, alignment);
        } catch (...) {
            live -= n;
            throw;
        }
    }
    void do_deallocate(void *p, std::size_t n, std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p, n, alignment);
        live -= n;
    }
    bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {
        return this == &other;
    }
};
struct Occupied {
    Site site;
    int level;
    auto operator<=>(const Occupied &) const = default;
};
using Config = std::pmr::vector<Occupied>;
struct Hash {
    std::size_t operator()(const Site &s) const noexcept {
        std::size_t h = s.basis;
        for (int x : s.cell)
            h = h * 1000003u + unsigned(x);
        return h;
    }
    std::size_t operator()(const Config &s) const noexcept {
        std::size_t h = 0;
        for (const auto &v : s)
            h = (h * 0x9e3779b97f4a7c15ULL + (*this)(v.site)) * 101u + v.level;
        return h;
    }
};

struct Edge {
    int state;
    Cell shift;
    Complex value;
};
struct Node {
    const Config *config;
    Real energy;
    std::pmr::vector<Edge> edges;
    Node(const Config *c, Real e, Budget &support) : config(c), energy(e), edges(&support) {}
};

struct Graph {
    const std::vector<Spin> &spins;
    Budget &support;
    std::size_t cap;
    std::pmr::unordered_map<Config, int, Hash> index;
    std::pmr::deque<Node> nodes;
    std::vector<int> end;
    int insert(const Config &v) {
        auto [it, fresh] = index.try_emplace(v, int(nodes.size()));
        if (fresh) {
            if (nodes.size() >= cap)
                throw std::length_error("virtual configuration count exceeds max_states");
            Real e = 0;
            for (auto &x : v)
                e += x.level * spins[x.site.basis].gap;
            nodes.emplace_back(&it->first, e, support);
        }
        return it->second;
    }
    // Generate the row from the conjugate of an outgoing matrix element.
    // An occupied set need not be connected. A final canonical translation
    // labels an edge, even if its endpoints are the very same configuration.
    template <class Visit> void moves(int id, Visit visit) const {
        const auto &state = *nodes[id].config;
        Config next;
        next.reserve(state.size() + 1);
        Real diag = 0;
        for (int i = 0; i < int(state.size()); ++i) {
            auto [x, a] = state[i];
            auto &spin = spins[x.basis];
            diag += a * spin.shift;
            for (auto &link : spin.links) {
                Site y{x.cell + link.to.cell, link.to.basis};
                auto at = std::lower_bound(state.begin(), state.end(), Occupied{y, 0});
                bool present = at != state.end() && at->site == y;
                int j = int(at - state.begin());
                int b = present ? at->level : 0;
                // Both orientations see the diagonal. Transfers are directed.
                if (present && x < y)
                    diag += a * b * link.zz;
                auto emit = [&](int step, bool transfer, Complex value) {
                    if (value == Complex{})
                        return;
                    next.assign(state.begin(), state.end());
                    if (transfer)
                        --next[i].level;
                    if (!present)
                        next.insert(next.begin() + j, {y, 1});
                    else if ((next[j].level += step) == 0)
                        next.erase(next.begin() + j);
                    if (transfer && a == 1)
                        next.erase(next.begin() + i + (!present && j <= i));
                    Cell shift = next.front().site.cell;
                    for (auto &s : next)
                        s.site.cell = s.site.cell - shift;
                    visit(next, shift, std::conj(value));
                };
                if (b < int(link.raise.size())) {
                    emit(1, true, link.transfer(a - 1, b));
                    emit(1, false, -Real(a) * link.raise[b]);
                }
                if (b)
                    emit(-1, false, -Real(a) * std::conj(link.raise[b - 1]));
            }
        }
        if (diag != 0)
            visit(state, Cell{}, Complex(diag));
    }

    Graph(const std::vector<Spin> &s, Budget &mem, const Limits &limits, int depth,
          Progress progress)
        : spins(s), support(mem),
          cap(std::min<std::size_t>(limits.max_states.value_or(INT_MAX), INT_MAX)), index(&mem),
          nodes(&mem) {
        for (int a = 0; a < int(spins.size()); ++a)
            insert({{{{}, a}, 1}});
        end.push_back(int(nodes.size()));
        for (int level = 0; level < depth; ++level) {
            for (int i = level ? end[level - 1] : 0; i < end[level]; ++i) {
                moves(i, [&](const Config &v, Cell shift, Complex z) {
                    int j = insert(v);
                    nodes[i].edges.push_back({j, shift, z});
                    // Keep incoming edges for the last shell without
                    // generating a further shell of configurations.
                    if (level + 1 == depth && j >= end[level])
                        nodes[j].edges.push_back({i, Cell{} - shift, std::conj(z)});
                });
                nodes[i].edges.shrink_to_fit();
            }
            end.push_back(int(nodes.size()));
            if (progress)
                progress(level + 1, nodes.size());
        }
    }
    // Configurations are only needed for search and for the odd middle edge.
    void discard_index() {
        for (auto &node : nodes)
            node.config = nullptr;
        index.clear();
        index.rehash(0);
    }
    void restrict_rows(int count) {
        while (int(nodes.size()) > count)
            nodes.pop_back();
    }
    template <class Visit> void row(int i, int n, int order, Visit visit) const {
        for (auto &edge : nodes[i].edges)
            visit(edge);
        // At odd order an edge within the most distant shell can occur
        // in the middle. Generate it once, without retaining that adjacency.
        if (order % 2 && n == order / 2 + 1) {
            int first = order == 1 ? 0 : end[order / 2 - 1];
            if (i >= first)
                moves(i, [&](const Config &v, Cell shift, Complex z) {
                    auto it = index.find(v);
                    if (it != index.end() && it->second >= first)
                        visit(Edge{it->second, shift, z});
                });
        }
    }
};

// A wave row carries (source cell minus canonical row cell, source flavor).
// Products convolve those displacements. Only the adjoint reverses them.
struct Entry {
    Site key;
    Complex value;
};
using Row = std::pmr::vector<Entry>;
using Wave = std::pmr::vector<Row>;
// Reuse the sparse accumulator across rows on one worker. Small sums use
// linear search. A flat index avoids allocating one hash node per product.
struct Sum {
    Row values;
    std::pmr::vector<std::size_t> slots;
    explicit Sum(Budget &mem) : values(&mem), slots(&mem) {}
    std::size_t slot(Site key) const {
        std::size_t h = Hash{}(key);
        h ^= h >> 16;
        auto at = h & (slots.size() - 1);
        while (slots[at] && values[slots[at] - 1].key != key)
            at = (at + 1) & (slots.size() - 1);
        return at;
    }
    Complex &entry(Site key) {
        if (slots.empty() && values.size() < 10) {
            for (auto &v : values)
                if (v.key == key)
                    return v.value;
        } else {
            if (slots.size() < 2 * (values.size() + 1)) {
                slots.assign(std::max<std::size_t>(32, slots.size() * 2), 0);
                for (std::size_t i = 0; i < values.size(); ++i)
                    slots[slot(values[i].key)] = i + 1;
            }
            auto at = slot(key);
            if (slots[at])
                return values[slots[at] - 1].value;
            slots[at] = values.size() + 1;
        }
        return values.emplace_back(Entry{key, {}}).value;
    }
    void add(const Row &row, Cell shift, Complex z) {
        for (const auto &[s, x] : row)
            entry({shift + s.cell, s.basis}) += z * x;
    }
    void product(const Row &a, const Wave &b, Real factor = 1) {
        for (const auto &[s, x] : a)
            add(b[s.basis], s.cell, x * factor);
    }
    void finish(Row &out) {
        out.reserve(values.size());
        for (const auto &[key, value] : values) {
            if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                throw std::overflow_error("nonfinite virtual hopping coefficient");
            if (value != Complex{})
                out.push_back({key, value});
        }
        std::sort(out.begin(), out.end(),
                  [](const Entry &a, const Entry &b) { return a.key < b.key; });
        values.clear();
        std::fill(slots.begin(), slots.end(), 0);
    }
};

template <class F> void parallel(int count, int threads, F run) {
    std::exception_ptr error;
    std::atomic<bool> failed{};
#ifdef GLC_HAVE_OPENMP
#pragma omp parallel for schedule(static) if (threads > 1 && count > 32) num_threads(threads)
#endif
    for (int i = 0; i < count; ++i) {
        if (failed.load(std::memory_order_relaxed))
            continue;
        try {
#ifdef GLC_HAVE_OPENMP
            run(i, omp_get_thread_num());
#else
            run(i, 0);
#endif
        } catch (...) {
            if (!failed.exchange(true))
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
}

// P Omega = I. A=P H Omega, G=Omega^dagger Omega, R=sqrt(G).
// The exact product vacuum has no overlap correction, so the connected
// projective gauge is C R = R A with the positive root R_0 = I.
void recurse(Graph &graph, int order, int threads, Budget &mem, GroundResult &out,
             VirtualStats &stats) {
    const int count = graph.end.front();
    std::pmr::vector<Wave> omega(&mem), effective(&mem), root(&mem), canonical(&mem);
    for (auto *series : {&omega, &effective, &root, &canonical})
        series->resize(order + 1);
    omega[0].resize(count);
    for (int i = 0; i < count; ++i) {
        omega[0][i].push_back({{{}, i}, 1});
        auto &row = out.hopping[{i, i, {}}];
        row.resize(order + 1);
        row[0] = graph.spins[i].gap;
    }
    // The last square-root coefficient only multiplies the commutator
    // with the reference block. It cancels for a common one-particle gap.
    bool flat = std::all_of(graph.spins.begin(), graph.spins.end(),
                            [&](const Spin &s) { return s.gap == graph.spins.front().gap; });
    const int metric_order = flat ? order - 1 : order;
    std::pmr::vector<Wave> gram(&mem);
    gram.resize(order + 1);
    std::vector<Sum> sums, scratch;
    for (int i = 0; i < threads; ++i)
        scratch.emplace_back(mem);
    if (order % 2 == 0)
        graph.discard_index();
    for (int i = 0; i < count; ++i)
        sums.emplace_back(mem);
    for (int n = 1; n <= order; ++n) {
        // A contribution needs both a path from P and a return to P.
        const int rows = graph.end[std::min(n, order - n)];
        auto &w = omega[n];
        w.resize(rows);
        effective[n].resize(count);
        parallel(rows, threads, [&](int i, int tid) {
            auto &sum = scratch[tid];
            graph.row(i, n, order, [&](const Edge &e) {
                if (e.state < int(omega[n - 1].size()))
                    sum.add(omega[n - 1][e.state], e.shift, e.value);
            });
            if (i < count) {
                sum.finish(effective[n][i]);
                return;
            }
            for (int k = 1; k < n && i < int(omega[n - k].size()); ++k)
                sum.product(omega[n - k][i], effective[k], -1);
            for (auto &[s, z] : sum.values)
                z /= graph.spins[s.basis].gap - graph.nodes[i].energy;
            sum.finish(w[i]);
        });
        std::size_t entries = 0;
        for (auto &row : w)
            entries += row.size();
        out.largest_wavefunction_entries = std::max(out.largest_wavefunction_entries, entries);
        if (order % 2 && n == order / 2 + 1)
            graph.discard_index();
        // Contract each pair as soon as both waves exist. Store only half
        // the Gram sum and add its adjoint below. This leaves no future
        // metric term dependent on a row past its last return step.
        for (int k = 1; k <= n && k + n <= metric_order; ++k) {
            auto &half = gram[k + n];
            if (half.empty())
                half.resize(count);
            for (int a = 0; a < count; ++a)
                sums[a].add(half[a], {}, 1);
            const auto &x = omega[k];
            for (std::size_t i = count; i < std::min(x.size(), w.size()); ++i)
                for (const auto &[s, z] : x[i])
                    sums[s.basis].add(w[i], Cell{} - s.cell,
                                      k == n ? std::conj(z) / Real(2) : std::conj(z));
            for (int a = 0; a < count; ++a) {
                half[a].clear();
                sums[a].finish(half[a]);
            }
        }
        if (n < order && n >= order / 2) {
            // V needs the current wave one edge beyond the next shell.
            // All older terms occur at the same row in the folded products.
            int next = graph.end[order - n - 1];
            graph.restrict_rows(next);
            for (int k = 1; k < n; ++k)
                if (int(omega[k].size()) > next)
                    omega[k].resize(next);
        }
        root[n].resize(count);
        canonical[n].resize(count);
        if (n <= metric_order) {
            for (int a = 0; a < int(gram[n].size()); ++a) {
                sums[a].add(gram[n][a], {}, 1);
                for (const auto &[s, z] : gram[n][a])
                    sums[s.basis].entry({Cell{} - s.cell, a}) += std::conj(z);
            }
            for (int a = 0; a < count; ++a) {
                for (int k = 1; k < n; ++k)
                    sums[a].product(root[k][a], root[n - k], -1);
                for (auto &[_, z] : sums[a].values)
                    z /= 2;
                sums[a].finish(root[n][a]);
            }
        }
        for (int a = 0; a < count; ++a) {
            auto &sum = sums[a];
            sum.add(effective[n][a], {}, 1);
            for (auto &[s, z] : root[n][a])
                sum.entry(s) += z * (graph.spins[s.basis].gap - graph.spins[a].gap);
            for (int k = 1; k < n; ++k) {
                sum.product(root[n - k][a], effective[k]);
                sum.product(canonical[k][a], root[n - k], -1);
            }
            sum.finish(canonical[n][a]);
            for (auto &[s, z] : canonical[n][a]) {
                auto &c = out.hopping[{a, s.basis, s.cell}];
                if (c.empty())
                    c.resize(order + 1);
                c[n] = z;
            }
        }
    }
    for (auto &[key, c] : out.hopping) {
        auto it = out.hopping.find({key.b, key.a, Cell{} - key.displacement});
        for (int n = 1; n <= order; ++n) {
            Complex z = it == out.hopping.end() ? Complex{} : std::conj(it->second[n]);
            Real error = std::abs(z - c[n]);
            stats.hermiticity_error = std::max(stats.hermiticity_error, error);
            if (error > Real(1e-10L) * (1 + std::abs(z) + std::abs(c[n])))
                throw std::runtime_error("virtual hopping lost Hermiticity");
        }
    }
}
} // namespace

GroundResult virtual_hopping(const Model &m, const Reference &ref, std::size_t order,
                             const Limits &limits, Progress progress, VirtualStats &stats) {
    if (order > 32)
        throw std::invalid_argument("virtual hopping supports orders through 32");
    if (limits.threads < 1 || limits.threads > 256)
        throw std::invalid_argument("virtual threads must be in [1,256]");
#ifndef GLC_HAVE_OPENMP
    if (limits.threads != 1)
        throw std::invalid_argument("this build has no OpenMP support");
#endif
    if (ref.kind != Reference::Kind::HighField || !limits.projective_bloch || !limits.parity_bloch)
        throw std::invalid_argument("virtual needs high_field and projective Bloch normalization");
    auto started = Clock::now();
    GroundResult out;
    if (limits.max_states && m.atoms.size() > *limits.max_states)
        throw std::length_error("virtual reference block exceeds max_states");
    // Bound dense local preparation before asking for eigenframes. Frames
    // and link factors are independent of the size of the configuration graph.
    m.validate();
    std::size_t room = limits.max_dense_workspace_bytes;
    auto charge = [&](std::size_t entries) {
        if (entries > room / sizeof(Complex))
            throw std::length_error("virtual spin preparation exceeds max_local_workspace_bytes");
        room -= entries * sizeof(Complex);
    };
    for (const auto &a : m.atoms) {
        const auto d = std::size_t(a.twice_spin + 1);
        charge(16 * d * d);
    }
    for (const auto &b : m.bonds) {
        auto d = std::size_t(m.atoms[b.a].twice_spin), e = std::size_t(m.atoms[b.b].twice_spin);
        charge(2 * d * e + d + e);
    }
    auto spins = prepare(m, ref, out, stats, int(order));
    out.worker_threads = limits.threads;
    Budget support("max_support_workspace_bytes", limits.max_support_workspace_bytes);
    Budget waves("max_local_workspace_bytes", room);
    Graph graph(spins, support, limits, order / 2, progress);
    stats.states.assign(graph.end.begin(), graph.end.end());
    stats.support_bytes = support.peak;
    out.phase_seconds["virtual_graph"] = seconds_since(started);
    recurse(graph, int(order), limits.threads, waves, out, stats);
    stats.wave_bytes = waves.peak;
    stats.preparation_bytes = limits.max_dense_workspace_bytes - room;
    out.phase_seconds["total"] = seconds_since(started);
    return out;
}
} // namespace glc
