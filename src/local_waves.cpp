#include "local_waves.hpp"
#include <algorithm>
#include <bit>
#include <memory>
#include <type_traits>

namespace glc::local_detail {
namespace {
template <class T>
using RowMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct SparseWorkspaceExceeded : std::length_error {
    using std::length_error::length_error;
};

// Rows are in nondecreasing cut distance after a prefix of retained
// states. Allocate entries in slabs so growing a history never needs two
// copies of the largest power. Row pointers and all other dense storage
// have been reserved separately before requesting slabs.
struct Budget {
    std::size_t current, limit;
    std::size_t &peak;
    void reserve(std::size_t bytes) {
        if (bytes > limit - current)
            throw SparseWorkspaceExceeded("sparse wave history exceeds max_local_workspace_bytes");
        current += bytes;
        peak = std::max(current, peak);
    }
};

template <class T> struct Wave {
    static constexpr int chunk = 4096;
    struct Slab {
        T value[chunk];
        int column[chunk];
    };
    std::vector<std::unique_ptr<Slab>> blocks;
    std::vector<std::size_t> offsets;
    std::size_t size = 0;
    explicit Wave(int rows) {
        offsets.reserve(std::size_t(rows) + 1);
        offsets.push_back(0);
    }
    void append(Budget &budget, int j, T x) {
        if (x == T{})
            return;
        const auto loc = size % chunk;
        if (!loc) {
            budget.reserve(sizeof(Slab) + 4 * sizeof(void *));
            blocks.emplace_back(new Slab);
        }
        auto &block = *blocks.back();
        block.value[loc] = x;
        block.column[loc] = j;
        ++size;
    }
    void next() {
        offsets.push_back(size);
    }
    bool active(int i) const {
        return i >= 0 && std::size_t(i) + 1 < offsets.size() && offsets[i] != offsets[i + 1];
    }
    template <class F> void visit(int i, F visit_entry) const {
        if (!active(i))
            return;
        auto j = offsets[i], last = offsets[i + 1];
        while (j < last) {
            const auto &block = *blocks[j / chunk];
            auto loc = j % chunk;
            const auto end = std::min<std::size_t>(chunk, loc + last - j);
            j += end - loc;
            for (; loc < end; ++loc)
                visit_entry(block.column[loc], block.value[loc]);
        }
    }
};

struct Kernel final : SectorProvider {
    Space &space;
    TransposedActions links, q;
    int order;
    std::size_t fixed, limit, first_links = 0;
    std::size_t nonzeros = 0;
    bool reuse_rows = false;
    std::size_t &peak;
    // The normalized vacuum is the only full source-side history.
    // Both its support and its columns are indexed by exact component.
    std::vector<int> vacuum;
    bool real = true;
    RowMatrix<Real> real_phi;
    RowMatrix<Complex> complex_phi;
    Kernel(Space &s, const std::vector<Action> &bonds, const std::vector<Action> &probes_, int n,
           std::size_t budget, std::size_t &watermark)
        : space(s), links(bonds), q(probes_), order(n), fixed(0), limit(budget), peak(watermark) {
        probes = int(q.ops.size());
        const auto p = std::max(s.singles.size(), s.basis.pairs.size());
        // Global index, domain ordering, all row offsets, sector metrics,
        // rotations and probe contractions. Slabs are charged on demand.
        const long double reserve =
            (n + 1.L) * sizeof(Complex) * (20.L * p * p + 6.L * p * probes + probes) +
            (s.basis.skipped ? sizeof(std::uint64_t) * ((n + 1.L) * p + 1) * ((p + 63) / 64) : 0) +
            s.size() * (8.L * sizeof(int) + (n + 1.L) * sizeof(std::size_t));
        if (reserve > limit)
            throw SparseWorkspaceExceeded(
                "sparse sector workspace exceeds max_local_workspace_bytes");
        fixed = std::size_t(reserve);
        const auto retained = 1 + s.singles.size() + s.basis.pairs.size();
        Real norm = 0;
        std::vector<std::pair<int, Complex>> entries;
        partition_sectors(s.basis, int(s.size()), [&](int i, const auto &edge) {
            // All rows form a single invariant domain. This union affects
            // the partition only, never the Hamiltonian or its norm.
            if (s.basis.protected_shells)
                edge(0);
            entries.clear();
            for (const auto &op : links.ops)
                s.projected(i, op, [&](int j, Complex z) { entries.emplace_back(j, z); });
            // Preserve the original order for equal indices. Sum every
            // contribution before deciding whether an edge exists.
            std::stable_sort(entries.begin(), entries.end(),
                             [](auto a, auto b) { return a.first < b.first; });
            for (std::size_t k = 0; k < entries.size();) {
                auto [j, v] = entries[k++];
                while (k < entries.size() && entries[k].first == j)
                    v += entries[k++].second;
                if (v != Complex{}) {
                    edge(j);
                    ++nonzeros;
                    first_links += std::size_t(i) < retained && std::size_t(j) >= retained;
                    real &= v.imag() == 0;
                    norm += std::norm(v);
                }
            }
        });
        perturbation_norm = std::sqrt(norm);
        if (probes) {
            long double bytes = (order + 1.L) * s.basis.parts.front().rows.size() *
                                (real ? sizeof(Real) : sizeof(Complex));
            if (bytes > limit - fixed)
                throw SparseWorkspaceExceeded("sparse vacuum exceeds max_local_workspace_bytes");
            fixed += std::size_t(bytes);
        }
        peak = fixed;
    }

    // The dense solver uses the same components and order-dependent row
    // prefixes. Count only the columns sharing a component. A disconnected
    // collection of small blocks does not benefit from sparse wave storage.
    struct Profile {
        long double history = 0, first_slots = 0, max_entries = 0;
        int widest = 0;
        bool closed = true;
    };
    Profile profile() const {
        Profile p;
        const auto retained = 1 + space.singles.size() + space.basis.pairs.size();
        for (const auto &part : space.basis.parts) {
            long double rows = 0, first = 0;
            for (int i : part.rows) {
                const int d = space.basis.distance[i];
                rows += order + 1 - 2 * d;
                if (d <= 1 && std::size_t(i) >= retained)
                    ++first;
            }
            for (const auto &cols : part.columns) {
                if (!cols.empty() && cols.size() != part.rows.size())
                    p.closed = false;
                p.widest = std::max(p.widest, int(cols.size()));
                p.history += rows * cols.size();
                p.first_slots += first * cols.size();
                p.max_entries = std::max(p.max_entries, rows * cols.size());
            }
        }
        return p;
    }
    bool prefer_sparse(const Profile &p) const {
        // Sample the first perturbative step exactly during partitioning.
        // This is a cost heuristic only. Higher orders can fill in and no
        // wave entry is ever omitted on the basis of this estimate.
        // When every active component belongs to one retained sector,
        // all higher-order wave corrections are zero. A wide block then
        // benefits even on a small support (e.g. number-conserving pairs).
        if (p.closed)
            return p.widest >= 12;
        if (!first_links || 4.L * first_links > p.first_slots)
            return false;
        // A broad bank of probes can dominate even a narrow excitation
        // block. The matrix-free contraction streams those vectors.
        const auto sources = static_cast<long double>(probes) * space.size();
        if (p.widest >= 3 && sources >= 4096)
            return true;
        return p.widest >= 4 && p.history >= (probes ? 2048 : 4096);
    }
    std::size_t reservation(const Profile &p) {
        // A single sector history lives at a time. Even at full occupancy
        // its slabs need at most one partly used slab per power.
        const long double slabs = std::ceil(p.max_entries / Wave<Real>::chunk) + order + 1;
        const auto slab = real ? sizeof(Wave<Real>::Slab) : sizeof(Wave<Complex>::Slab);
        const long double bound = fixed + slabs * (slab + 4 * sizeof(void *));
        // Optional row cache. Do not reduce the slab budget to make it fit.
        const long double cache =
            static_cast<long double>(nonzeros) * sizeof(std::pair<int, Complex>) +
            2.L * space.size() * sizeof(std::size_t);
        if (space.basis.skipped && bound + cache <= limit && cache <= (64u << 20)) {
            reuse_rows = true;
            fixed += std::size_t(cache);
            return std::size_t(bound + cache);
        }
        return bound >= limit ? limit : std::size_t(bound);
    }

    template <class Scalar, class T>
    void contract(SectorFrame &out, const std::vector<int> &ordered,
                  const std::vector<Wave<T>> &omega, int count, bool bare,
                  const RowMatrix<T> &phi) const {
        using Table = RowMatrix<Scalar>;
        std::vector<Table> weights(order + 1, Table::Zero(count, probes));
        Table source(order + 1, probes);
        // Apply the probe at the output row, preserving components that
        // change a good quantum number. No D by probes history is formed.
        for (int i = 0; i < int(ordered.size()); ++i) {
            source.setZero();
            const int d = space.basis.distance[ordered[i]];
            int first = order + 1;
            for (int j = 0; j < probes; ++j)
                space.projected(ordered[i], q.ops[j], [&](int k, Complex z) {
                    if (vacuum[k] < 0)
                        return;
                    const int b = vacuum[k];
                    const int lo = std::max(d, space.basis.distance[k]);
                    for (int n = lo; n <= order - d; ++n) {
                        const auto value = phi(b, n);
                        if (value == T{})
                            continue;
                        first = std::min(first, n);
                        if constexpr (std::is_same_v<Scalar, Real>)
                            source(n, j) += value * z.real();
                        else
                            source(n, j) += value * z;
                    }
                });
            if (first > order)
                continue;
            for (int k = d; k + first <= order; ++k)
                omega[k].visit(i, [&](int a, T u) {
                    for (int j = first; j + k <= order; ++j)
                        weights[j + k].row(a) += Eigen::numext::conj(u) * source.row(j);
                });
        }
        for (const auto &w : weights)
            out.transitions.emplace_back(w.template cast<Complex>());
        if (bare) {
            std::vector<Matrix> scale;
            hermitian_sector(out.effective, out.metric_delta, &scale);
            for (int n = order; n >= 0; --n)
                for (int k = 1; k <= n; ++k)
                    out.transitions[n] += scale[k](0, 0) * out.transitions[n - k];
        }
    }

    SectorFrame solve(int sector, const std::vector<int> &retained,
                      const std::vector<int> &projected, const std::vector<int> &domain) override {
        if (real)
            return solve_typed(sector, retained, projected, domain, real_phi);
        return solve_typed(sector, retained, projected, domain, complex_phi);
    }

    template <class T>
    SectorFrame solve_typed(int sector, const std::vector<int> &retained,
                            const std::vector<int> &projected, const std::vector<int> &domain,
                            RowMatrix<T> &phi) {
        using Dense = RowMatrix<T>;
        Budget allocation{fixed, limit, peak};
        const int count = int(retained.size()), d = int(domain.size());
        const auto &distance = space.basis.distance;
        std::vector<int> ordered = retained, inverse(space.size(), -1);
        for (int a = 0; a < count; ++a)
            inverse.at(retained[a]) = a;
        for (int i : domain)
            if (inverse[i] < 0)
                ordered.push_back(i);
        if (int(ordered.size()) != d)
            throw std::logic_error("inconsistent sparse sector");
        std::stable_sort(ordered.begin() + count, ordered.end(),
                         [&](int i, int j) { return distance[i] < distance[j]; });
        std::vector<int> rows(order + 1, count);
        for (int i = count; i < d; ++i) {
            inverse[ordered[i]] = i;
            int k = distance[ordered[i]];
            for (int n = std::max(1, k); n <= order - k; ++n)
                ++rows[n];
        }
        std::vector<Wave<T>> omega;
        omega.reserve(order + 1);
        for (int m : rows)
            omega.emplace_back(m);
        std::vector<Dense> effective(order + 1, Dense::Zero(count, count));
        for (int a = 0; a < count; ++a) {
            omega[0].append(allocation, a, 1);
            omega[0].next();
            effective[0](a, a) = space.energies[retained[a]];
        }

        // Keep the incoming columns distinct even in the same symmetry
        // component. A folded return through b may open new columns, so
        // propagate the support of each effective row, not just V.
        using Mask = std::uint64_t;
        const int words = space.basis.skipped ? (count + 63) / 64 : 0;
        std::vector<Mask> folded(std::size_t(words) * count * (order + 1)), live(words);
        std::vector<std::pair<int, T>> cache;
        std::vector<std::pair<std::size_t, std::size_t>> spans;
        if (reuse_rows) {
            cache.reserve(nonzeros);
            spans.resize(d, {std::size_t(-1), 0});
        }
        Dense rhs(1, count);
        std::vector<std::pair<int, T>> entries;
        const bool protected_shells = space.basis.protected_shells;
        SectorFrame frame;
        std::array<Real, 33> norms{}; // local order limit is 32
        norms[0] = std::sqrt(Real(count));
        for (int n = 1; n <= order; ++n) {
            Real leakage = 0;
            if (protected_shells) {
                Real scale = perturbation_norm * norms[n - 1];
                for (int k = 1; k < n; ++k)
                    scale += norms[n - k] * effective[k].norm();
                leakage = scale * 4096 * std::numeric_limits<Real>::epsilon() * d;
                if (!std::isfinite(leakage))
                    throw std::runtime_error("invalid sparse representation residual scale");
            }
            for (int i = 0; i < rows[n]; ++i) {
                const int row = ordered[i];
                rhs.setZero();
                std::fill(live.begin(), live.end(), 0);
                auto step = [&](int j, T v) {
                    omega[n - 1].visit(j, [&](int a, T u) {
                        if (words)
                            live[a / 64] |= Mask(1) << (a % 64);
                        rhs(0, a) += v * u;
                    });
                };
                if (reuse_rows && spans[i].first != std::size_t(-1)) {
                    for (auto j = spans[i].first; j < spans[i].second; ++j)
                        step(cache[j].first, cache[j].second);
                } else {
                    entries.clear();
                    for (const auto &op : links.ops)
                        space.projected(row, op, [&](int j, Complex z) {
                            if (inverse[j] < 0 || (!reuse_rows && !omega[n - 1].active(inverse[j])))
                                return;
                            if constexpr (std::is_same_v<T, Real>)
                                entries.emplace_back(inverse[j], z.real());
                            else
                                entries.emplace_back(inverse[j], z);
                        });
                    std::stable_sort(entries.begin(), entries.end(),
                                     [](auto a, auto b) { return a.first < b.first; });
                    auto first = cache.size();
                    for (std::size_t k = 0; k < entries.size();) {
                        auto [j, v] = entries[k++];
                        while (k < entries.size() && entries[k].first == j)
                            v += entries[k++].second;
                        if (v != T{}) {
                            if (reuse_rows)
                                cache.emplace_back(j, v);
                            step(j, v);
                        }
                    }
                    if (reuse_rows)
                        spans[i] = {first, cache.size()};
                }
                if (i < count) {
                    effective[n].row(i) = rhs;
                    if (words)
                        for (int a = 0; a < count; ++a)
                            if (rhs(0, a) != T{})
                                folded[(n * count + i) * words + a / 64] |= Mask(1) << (a % 64);
                } else {
                    for (int k = 1; k < n; ++k)
                        omega[n - k].visit(i, [&](int b, T u) {
                            if (!words) {
                                rhs.row(0) -= u * effective[k].row(b);
                                return;
                            }
                            for (int j = 0; j < words; ++j) {
                                auto mask = folded[(k * count + b) * words + j];
                                live[j] |= mask;
                                for (; mask; mask &= mask - 1) {
                                    int a = j * 64 + std::countr_zero(mask);
                                    rhs(0, a) -= u * effective[k](b, a);
                                }
                            }
                        });
                    auto store = [&](int a) {
                        if (rhs(0, a) == T{})
                            return;
                        Real e = space.energies[retained[a]], f = space.energies[row];
                        if (protected_shells &&
                            std::abs(e - f) <=
                                representation_window * std::max(std::abs(e), std::abs(f))) {
                            const Real residual = std::abs(rhs(0, a));
                            frame.peak_forbidden_rhs = std::max(frame.peak_forbidden_rhs, residual);
                            if (!(residual <= leakage))
                                throw std::runtime_error(
                                    "leakage into a symmetry-forbidden sparse block at order " +
                                    std::to_string(n));
                            return;
                        }
                        if (std::abs(e - f) <= 1e-13L * std::max(std::abs(e), std::abs(f)))
                            throw std::runtime_error("resonance in sparse sector recursion");
                        T x = rhs(0, a) / (e - f);
                        if (protected_shells)
                            norms[n] += std::norm(x);
                        omega[n].append(allocation, a, x);
                    };
                    if (words) {
                        int skipped = count;
                        for (int j = 0; j < words; ++j) {
                            skipped -= std::popcount(live[j]);
                            for (auto mask = live[j]; mask; mask &= mask - 1)
                                store(j * 64 + std::countr_zero(mask));
                        }
                        *space.basis.skipped += skipped;
                    } else
                        for (int a = 0; a < count; ++a)
                            store(a);
                }
                omega[n].next();
            }
            if (protected_shells)
                norms[n] = std::sqrt(norms[n]);
        }

        for (int n = 0; n <= order; ++n) {
            frame.effective.emplace_back(effective[n].template cast<Complex>());
            frame.overlap.emplace_back(Matrix::Zero(projected.size(), count));
            for (int j = 0; j < int(projected.size()); ++j)
                omega[n].visit(inverse.at(projected[j]),
                               [&](int a, T x) { frame.overlap.back()(j, a) = x; });
            Dense metric = Dense::Zero(count, count);
            for (int k = 1; 2 * k <= n; ++k) {
                Dense block = Dense::Zero(count, count);
                for (int i = count; i < std::min(rows[k], rows[n - k]); ++i)
                    omega[k].visit(i, [&](int a, T x) {
                        omega[n - k].visit(
                            i, [&](int b, T y) { block(a, b) += Eigen::numext::conj(x) * y; });
                    });
                metric += block;
                if (2 * k != n)
                    metric += block.adjoint();
            }
            frame.metric_delta.emplace_back(metric.template cast<Complex>());
        }
        if (!probes)
            return frame;
        if (sector == 0) {
            if (count != 1)
                throw std::logic_error("nonunique vacuum in sparse wave calculation");
            std::vector<Matrix> scale;
            hermitian_sector(frame.effective, frame.metric_delta, &scale);
            phi.setZero(d, order + 1);
            vacuum = inverse;
            for (int k = 0; k <= order; ++k)
                for (int i = 0; i < rows[k]; ++i)
                    omega[k].visit(i, [&](int, T u) {
                        for (int n = k; n <= order; ++n)
                            phi(i, n) +=
                                u * checked_real(scale[n - k](0, 0), "sparse vacuum normalization");
                    });
        }
        if constexpr (std::is_same_v<T, Real>) {
            if (q.real) {
                contract<Real>(frame, ordered, omega, count, sector == 0, phi);
                return frame;
            }
        }
        contract<Complex>(frame, ordered, omega, count, sector == 0, phi);
        return frame;
    }
};
} // namespace

std::optional<FinitePair> sparse_local_waves(Space &space, const std::vector<Action> &bonds,
                                             const std::vector<Action> &probes, int order,
                                             std::size_t budget, std::size_t &peak,
                                             Workspace &workspace,
                                             std::optional<Workspace::Lease> &lease, bool automatic,
                                             bool &workspace_switch) {
    if (!space.compact)
        throw std::invalid_argument("sparse_waves requires certified local state separation");
    // Avoid the matrix-free partition pass on small or very narrow solves.
    const auto width = std::max(space.singles.size(), space.basis.pairs.size());
    const bool all_retained = space.size() == 1 + space.singles.size() + space.basis.pairs.size();
    if (automatic && (order < 3 || (space.size() < 96 && !(all_retained && width >= 12)) ||
                      width < (probes.empty() ? 8u : 4u)))
        return std::nullopt;
    try {
        Kernel kernel(space, bonds, probes, order, budget, peak);
        const auto profile = kernel.profile();
        if (automatic && !kernel.prefer_sparse(profile))
            return std::nullopt;
        const auto reserve = kernel.reservation(profile);
        lease.emplace(workspace, reserve);
        kernel.limit = reserve;
        return finite_pair(space.basis, space.energies, Sparse{}, order, {}, &kernel);
    } catch (const SparseWorkspaceExceeded &) {
        if (!automatic)
            throw;
        lease.reset();
        workspace_switch = true;
        return std::nullopt;
    }
}
} // namespace glc::local_detail
