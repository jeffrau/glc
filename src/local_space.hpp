#pragma once
#include "finite_kernels.hpp"
#include "glc/local_clusters.hpp"
#include "representations.hpp"
#include "support_workspace.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
namespace glc::local_detail {
inline FactoredOperator rotate_component(const CompiledModel &m, const ProbeComponent &component,
                                         int dimension, bool hermitian = true) {
    auto op = component.op;
    if (hermitian)
        op.validate();
    else {
        // An ordered A^dagger B measurement may have non-Hermitian sources.
        // rotate() below checks dimensions and finiteness of each matrix.
        if (op.factors.empty() || !op.filters.empty() ||
            (op.sites.size() != 1 && (op.sites.size() != 2 || op.sites[0] == op.sites[1])))
            throw std::invalid_argument("invalid local moment probe");
        for (const auto &f : op.factors)
            if (!std::isfinite(f.c.real()) || !std::isfinite(f.c.imag()) ||
                (op.sites.size() == 1 && f.right.size()))
                throw std::invalid_argument("invalid local moment probe factor");
    }
    if (!component.position.allFinite() || op.sites.front().cell != Cell{})
        throw std::invalid_argument("probe needs a finite center and first endpoint in cell zero");
    for (auto s : op.sites) {
        if (s.basis < 0 || s.basis >= int(m.frames.size()))
            throw std::invalid_argument("invalid probe endpoint");
        for (int k = 0; k < 3; ++k)
            if ((k >= dimension && s.cell[k]) ||
                std::abs(int64_t(s.cell[k])) > std::numeric_limits<int>::max() / 128)
                throw std::invalid_argument("invalid probe translation");
    }
    for (auto &f : op.factors) {
        f.left = m.rotate(op.sites[0].basis, f.left);
        if (op.sites.size() == 2)
            f.right = m.rotate(op.sites[1].basis, f.right);
    }
    return op;
}
using State = std::vector<int>;
using Column = std::vector<std::pair<int, Complex>>;
using Columns = std::map<int, Column>;

// Local factors are immutable for one expansion. Share an input column
// across translations, clusters and workers, but never across models.
// Row generation for the sparse solver uses the transposed factors.
struct ColumnSlot {
    std::once_flag ready;
    Column values;
};
using ColumnPair = std::array<ColumnSlot, 2>;
using BondTables = std::vector<std::unique_ptr<ColumnPair[]>>;
inline BondTables bond_tables(const CompiledModel &m, std::size_t &budget) {
    BondTables tables(m.terms.size());
    // Reserve at most a quarter of the kernel cache, accounting for both
    // orientations at full density. Larger operators stay lazy per action.
    std::size_t remaining = budget / 4;
    for (std::size_t i = 0; i < m.terms.size(); ++i) {
        const auto &op = m.terms[i];
        const std::size_t n =
            op.left_dimension() * (op.sites.size() == 1 ? 1 : op.factors.front().right.rows());
        if (n > 256)
            continue;
        const auto bytes = n * (sizeof(ColumnPair) + 2 * n * sizeof(Column::value_type));
        if (bytes <= remaining) {
            tables[i] = std::make_unique<ColumnPair[]>(n);
            remaining -= bytes;
            budget -= bytes;
        }
    }
    return tables;
}
struct Action {
    const FactoredOperator *op;
    int a, b, d;
    mutable Columns cache;
    Real scale = 1;
    ColumnPair *shared;
    bool transposed = false;
    Action(const FactoredOperator &term, Cell shift, const std::vector<Site> &sites,
           ColumnPair *table = nullptr)
        : op(&term), b(-1), d(term.left_dimension()), shared(table) {
        auto index = [&](Site site) {
            site.cell = site.cell + shift;
            auto it = std::lower_bound(sites.begin(), sites.end(), site);
            if (it == sites.end() || *it != site)
                throw std::logic_error("missing endpoint");
            return int(it - sites.begin());
        };
        a = index(term.sites[0]);
        if (term.sites.size() > 1)
            b = index(term.sites[1]);
    }
    void use_transpose(const FactoredOperator &term) {
        op = &term;
        transposed = true;
        cache.clear();
    }
    const Column &column(int input) const {
        if (shared) {
            auto &slot = shared[input][transposed];
            std::call_once(slot.ready, [&] { slot.values = op->column(input); });
            return slot.values;
        }
        auto [it, fresh] = cache.try_emplace(input);
        if (fresh)
            it->second = op->column(input);
        return it->second;
    }
    template <class F> void apply(const State &x, F accept) const {
        int input = x[a] + (b >= 0 ? d * x[b] : 0);
        State out = x;
        for (auto [row, z] : column(input)) {
            out[a] = row % d;
            if (b >= 0)
                out[b] = row / d;
            accept(out, scale * z);
        }
    }
};
struct TransposedActions {
    std::vector<FactoredOperator> terms;
    std::vector<Action> ops;
    bool real = true;
    explicit TransposedActions(const std::vector<Action> &columns) {
        terms.reserve(columns.size());
        ops.reserve(columns.size());
        for (const auto &a : columns) {
            auto &op = terms.emplace_back(*a.op);
            for (auto &f : op.factors) {
                f.left.transposeInPlace();
                if (a.b >= 0)
                    f.right.transposeInPlace();
                if (f.c.imag() != 0 || (f.left.imag().array() != 0).any() ||
                    (a.b >= 0 && (f.right.imag().array() != 0).any()))
                    real = false;
            }
            auto &t = ops.emplace_back(a);
            t.use_transpose(op);
        }
    }
};

struct Single {
    int site, level, flavor;
};
// A single interval for all retained levels can overlap other grades even
// when the actual sums are disjoint. Add one block at a time, keeping
// distinct sums by grade on the untruncated product. Nonnegative gaps
// allow an upper cutoff above every retained energy. Never round or merge
// nearby values. On excessive work or a close pair, use the full screen.
inline bool separated_sums(const CompiledModel &model, const std::vector<Site> &sites, int sectors,
                           Real high) {
    constexpr Real margin = 1e-11L;
    const Real cutoff = sectors * high * (1 + 2 * margin);
    if (!std::isfinite(cutoff))
        return false;
    constexpr int outside = 3;
    using Bands = std::array<std::vector<Real>, 4>;
    Bands sums;
    sums[0].push_back(0);
    std::size_t remaining = 262144;
    for (auto s : sites) {
        const auto &f = model.frames[s.basis];
        Bands next;
        for (int level = 0; level < f.energies.rows(); ++level) {
            Real gap = (f.energies[level] - f.energies[0]).real();
            if (!std::isfinite(gap) || (level && gap <= 0))
                return false;
            if (gap > cutoff)
                continue;
            const bool retained = std::binary_search(f.retained.begin(), f.retained.end(), level);
            for (int grade = 0; grade <= outside; ++grade) {
                const int target = !level                        ? grade
                                   : retained && grade < sectors ? grade + 1
                                                                 : outside;
                for (Real e : sums[grade]) {
                    if (!remaining)
                        return false;
                    --remaining;
                    if (e + gap <= cutoff)
                        next[target].push_back(e + gap);
                }
            }
        }
        for (auto &band : next) {
            std::sort(band.begin(), band.end());
            band.erase(std::unique(band.begin(), band.end()), band.end());
        }
        sums = std::move(next);
    }
    for (int a = 0; a <= sectors; ++a)
        for (int b = a + 1; b <= outside; ++b) {
            std::size_t i = 0, j = 0;
            while (i < sums[a].size() && j < sums[b].size()) {
                const Real x = sums[a][i], y = sums[b][j];
                if (std::abs(x - y) <= margin * std::max(x, y))
                    return false;
                if (x < y)
                    ++i;
                else
                    ++j;
            }
        }
    return true;
}

// Complete energy sums by total character, before truncating the product.
// Only compare within a joint character. In particular, keep adding charges
// to outside states: a spectator can undo an earlier charge mismatch.
struct ChargeCheck {
    std::size_t peak_entries = 0;
    bool limited = false;
    bool prove(const CompiledModel &model, const std::vector<Site> &sites, int sectors, Real high,
               std::size_t budget) {
        using Key = std::vector<std::int64_t>;
        using Sum = std::tuple<Key, Real, int>;
        constexpr Real margin = 1e-11L;
        const Real cutoff = sectors * high * (1 + 2 * margin);
        if (!std::isfinite(cutoff) || model.internal_sectors.empty())
            return false;
        const auto width = model.internal_sectors.size();
        // Bound the two live trees, their nodes and temporary charge vectors.
        const auto cap = budget / (sizeof(Sum) + 128 + sizeof(int64_t) * width);
        auto stop = [&]() {
            limited = true;
            return false;
        };
        if (cap < 4)
            return stop();
        std::size_t work = 262144;
        std::set<Sum> sums;
        sums.emplace(Key(width), 0, 0);
        for (auto s : sites) {
            const auto &f = model.frames[s.basis];
            std::set<Sum> next;
            for (int level = 0; level < f.energies.rows(); ++level) {
                Real gap = (f.energies[level] - f.energies[0]).real();
                if (!std::isfinite(gap) || (level && gap <= 0))
                    return false;
                if (gap > cutoff)
                    continue;
                bool kept = std::binary_search(f.retained.begin(), f.retained.end(), level);
                for (auto &[key, e, grade] : sums) {
                    if (!work-- || sums.size() + next.size() + 3 > cap)
                        return stop();
                    if (e + gap > cutoff)
                        continue;
                    Key charge = key;
                    for (size_t i = 0; i < width; ++i) {
                        const auto &g = model.internal_sectors[i];
                        auto &q = g.charges[s.basis];
                        // A cluster has at most 2*32 endpoints. Each charge
                        // difference fits 33 signed bits before reduction.
                        charge[i] += int64_t(q[level]) - q[0];
                        if (g.modulus) {
                            charge[i] %= g.modulus;
                            if (charge[i] < 0)
                                charge[i] += g.modulus;
                        }
                    }
                    const int target = !level ? grade : kept && grade < sectors ? grade + 1 : 3;
                    next.emplace(std::move(charge), e + gap, target);
                }
            }
            peak_entries = std::max(peak_entries, sums.size() + next.size());
            sums = std::move(next);
        }
        // Sorted first by joint charge, then by energy. Any collision
        // between two grades contains an adjacent change of grade.
        for (auto it = std::next(sums.begin()); it != sums.end(); ++it) {
            const auto &[key, e, grade] = *it;
            const auto &[old, f, other] = *std::prev(it);
            if (key == old && grade != other && e - f <= margin * e)
                return false;
        }
        return true;
    }
};
// Disjoint intervals on the *untruncated* Hilbert space prove that no
// reachable external state is resonant. Try discrete sums before the full screen.
inline Separation separation(const CompiledModel &model, const std::vector<Site> &sites,
                             int sectors, ChargeCheck &charges, std::size_t budget) {
    if (!sectors)
        return Separation::interval;
    Real lo = std::numeric_limits<Real>::infinity(), hi = 0, other = lo;
    for (auto site : sites) {
        const auto &f = model.frames[site.basis];
        for (int i = 1; i < f.energies.rows(); ++i) {
            Real e = (f.energies[i] - f.energies[0]).real();
            if (std::binary_search(f.retained.begin(), f.retained.end(), i)) {
                lo = std::min(lo, e);
                hi = std::max(hi, e);
            } else
                other = std::min(other, e);
        }
    }
    if (sectors * hi < (1 - 1e-11L) * std::min(other, (sectors + 1) * lo))
        return Separation::interval;
    if (separated_sums(model, sites, sectors, hi))
        return Separation::sums;
    if (charges.prove(model, sites, sectors, hi, budget))
        return Separation::charges;
    return Separation::exhaustive;
}
struct Space {
    PairBasis basis;
    std::vector<Single> singles;
    std::vector<const State *> tuples;
    std::map<State, int> index;
    std::vector<int> dims, strides, ranks, direct;
    // Preserve rank arithmetic on a sparse product that fits an int
    // without allocating one direct lookup entry per possible state.
    std::optional<std::unordered_map<int, int>> sparse_rank;
    bool ranked() const {
        return !direct.empty() || sparse_rank.has_value();
    }
    std::size_t support_bytes;
    std::size_t size() const {
        return ranked() ? ranks.size() : tuples.size();
    }
    void release_lookup() {
        std::vector<int>().swap(direct);
        std::vector<int>().swap(ranks);
        sparse_rank.reset();
        tuples.clear();
        index.clear();
    }
    int digit(int code, int site) const {
        return code / strides[site] % dims[site];
    }
    // The local product basis is mixed radix, with the first vertex
    // varying fastest. An action updates just its one or two digits.
    template <class F> void act(int i, const Action &op, F accept) const {
        const int code = ranks[i];
        const int a = digit(code, op.a), b = op.b >= 0 ? digit(code, op.b) : 0;
        for (auto [target, z] : op.column(a + op.d * b)) {
            int next = code + (target % op.d - a) * strides[op.a];
            if (op.b >= 0)
                next += (target / op.d - b) * strides[op.b];
            accept(next, op.scale * z);
        }
    }
    // Visit just the matrix elements in the current support. This is also
    // used by matrix-free wave operators on products too large to rank.
    template <class F> void projected(int i, const Action &op, F accept) const {
        if (ranked()) {
            act(i, op, [&](int code, Complex z) {
                if (sparse_rank) {
                    auto it = sparse_rank->find(code);
                    if (it != sparse_rank->end())
                        accept(it->second, z);
                } else if (int j = direct[code]; j >= 0) {
                    accept(j, z);
                }
            });
        } else {
            op.apply(*tuples[i], [&](const State &x, Complex z) {
                auto it = index.find(x);
                if (it != index.end())
                    accept(it->second, z);
            });
        }
    }

    // A contributing path must close through its other endpoint with the
    // remaining insertions. All of its cuts are already present in the
    // half-order support. Extend only the zero-insertion distances beyond
    // the midpoint. This leaves every retained endpoint in its original row.
    void filter_sources(const std::vector<Action> &bonds, const std::vector<Action> &probes,
                        int order, int insertions, int sectors,
                        std::vector<std::array<int, 3>> &distance) {
        const int half = order / 2;
        auto outside = [&](int i) {
            return distance[i][0] > half && (insertions == 1 || distance[i][1] > half);
        };
        std::vector<int> frontier;
        bool any = false;
        for (int i = 0; i < int(size()); ++i) {
            any |= outside(i);
            if (distance[i][0] == half)
                frontier.push_back(i);
        }
        if (!any)
            return;
        std::vector<int> next;
        for (int k = half; k < order && !frontier.empty(); ++k) {
            next.clear();
            for (int i : frontier)
                for (const auto &op : bonds)
                    projected(i, op, [&](int j, Complex) {
                        if (distance[j][0] > k + 1) {
                            distance[j][0] = k + 1;
                            next.push_back(j);
                        }
                    });
            frontier.swap(next);
        }

        // A dynamical insertion always has a vacuum endpoint. Either
        // that leg is the shorter one and crosses the probe, or the
        // opposite leg crosses the probe and the vacuum leg is longer.
        std::vector<std::array<int, 2>> vac;
        if (sectors) {
            vac.resize(size(), {order + 1, order + 1});
            std::vector<std::array<std::vector<int>, 2>> queue(order + 1);
            auto visit = [&](int i, int cost, int layer) {
                if (vac[i][layer] > cost) {
                    vac[i][layer] = cost;
                    queue[cost][layer].push_back(i);
                }
            };
            visit(0, 0, 0);
            for (int k = 0; k <= order; ++k)
                for (int layer = 0; layer <= 1; ++layer)
                    for (int i : queue[k][layer]) {
                        if (vac[i][layer] != k)
                            continue;
                        if (!layer && 2 * k < order)
                            for (const auto &op : probes)
                                projected(i, op, [&](int j, Complex) { visit(j, k, 1); });
                        if (k < order && (!layer || 2 * (k + 1) < order))
                            for (const auto &op : bonds)
                                projected(i, op, [&](int j, Complex) { visit(j, k + 1, layer); });
                    }
        }
        // For two static insertions both endpoints are the vacuum.
        // A cut with one insertion on each side was kept by outside().
        // A cut with both insertions on one side must still be able to
        // return without either. The same rule covers one static insertion.
        int used = 0;
        const int rows = int(size());
        for (int i = 0; i < rows; ++i) {
            const auto &d = distance[i];
            const bool drop =
                outside(i) && (sectors ? vac[i][1] + d[0] > order && vac[i][0] + d[1] > order
                                       : d[0] + d[insertions] > order);
            if (!direct.empty()) {
                int code = ranks[i];
                direct[code] = drop ? -1 : used;
                if (!drop)
                    ranks[used] = code;
            } else {
                auto it = index.find(*tuples[i]);
                if (drop)
                    index.erase(it);
                else {
                    it->second = used;
                    tuples[used] = tuples[i];
                }
            }
            if (!drop)
                distance[used++] = d;
        }
        if (!direct.empty())
            ranks.resize(used);
        else
            tuples.resize(used);
        distance.resize(used);
    }
    // For a vacuum energy only, a closed walk of length <= N can be
    // split into ceil(N/2) initial edges and floor(N/2) final edges.
    // In a directed graph the interior balls must be discovered separately.
    // A cut at step k has forward distance <= k and return distance <= N-k.
    struct VacuumCut {
        TransposedActions reverse;
        int order;
        // Forward amplitudes use discovery order. Returning amplitudes
        // use a different row permutation, in reverse BFS order.
        std::vector<int> forward, returning, rows;
        VacuumCut(const std::vector<Action> &bonds, int n) : reverse(bonds), order(n) {}
        bool back(int k) const {
            return 2 * k > order;
        }
        int height(int k) const {
            return back(k) ? returning[order - k] : forward[k];
        }
    };
    std::optional<VacuumCut> vacuum;

    template <class Expand>
    void discover_vacuum(const std::vector<Action> &bonds, int order, Expand expand) {
        auto &cut = vacuum.emplace(bonds, order);
        // The first-discovery order makes each forward ball a prefix.
        int begin = 0;
        basis.distance.push_back(0);
        for (int k = 0; k <= order / 2; ++k) {
            int end = int(size());
            cut.forward.push_back(end);
            if (k == order / 2)
                break;
            for (int i = begin; i < end; ++i)
                for (const auto &op : bonds)
                    expand(i, op, [](int) {});
            basis.distance.resize(size(), k + 1);
            begin = end;
        }
        if (!order)
            return;
        // A final edge may enter any state within floor(N/2)-1 return
        // steps. For odd N also admit the far endpoint of the middle
        // edge, even when it has no short forward path. Never infer
        // reciprocal support from approximate Hermiticity.
        std::vector<unsigned char> seen(size());
        seen[0] = 1;
        auto &queue = cut.rows;
        queue.push_back(0);
        std::size_t head = 0;
        for (int k = 0; k <= (order - 1) / 2; ++k) {
            const auto end = queue.size();
            cut.returning.push_back(int(end));
            if (k == (order - 1) / 2)
                break;
            for (; head < end; ++head)
                for (const auto &op : cut.reverse.ops)
                    expand(queue[head], op, [&](int row) {
                        if (seen.size() <= std::size_t(row))
                            seen.resize(row + 1);
                        if (!seen[row]) {
                            seen[row] = 1;
                            queue.push_back(row);
                        }
                    });
            basis.distance.resize(size(), k + 1);
        }
    }
    std::vector<Real> energies;
    bool compact;
    ChargeCheck charges;
    RepresentationCheck representations;
    std::size_t pre_filter_size = 0;
    Space(const CompiledModel &model, const std::vector<Site> &sites,
          const std::vector<Action> &bonds, const std::vector<Action> &probes, int sectors,
          int order, const Limits &limits, bool thermal, int insertions = 1,
          bool equal_time = false, std::size_t thermal_bytes = Limits::default_workspace_bytes,
          bool energy_only = false) {
        if (energy_only && (sectors || !probes.empty() || thermal))
            throw std::logic_error("vacuum energy cut requires a source-free ground state");
        support_bytes = limits.support_bytes_per_worker();
        if (!thermal && limits.compact_states && limits.reference_certificate)
            basis.separation = separation(model, sites, sectors, charges, support_bytes);
        compact = basis.separation != Separation::exhaustive;
        if (!compact && model.representations && limits.reference_certificate)
            basis.protected_shells = representations.prove(model, sites, sectors, support_bytes);
        if (basis.protected_shells && limits.compact_states) {
            compact = true;
            basis.separation = Separation::representations;
        }
        // The direct array is only an accelerator. Reserve at most one eighth
        // of the support budget and 128 MiB per worker. For large products
        // use sparse ranks or tuples, never a full-product state index.
        auto cap = std::min<std::size_t>(std::size_t(1) << 25, support_bytes / (8 * sizeof(int)));
        if (limits.max_states)
            cap = 32 * std::min(*limits.max_states, cap / 32);
        bool cut = energy_only && compact && limits.selection_rules;
        if (cut) {
            // If a small denominator could trigger the existing stability
            // diagnostic, retain the full reachable component and its scale.
            Real gap = std::numeric_limits<Real>::infinity(), width = 0;
            for (auto site : sites) {
                const auto &e = model.frames[site.basis].energies;
                gap = std::min(gap, (e[1] - e[0]).real());
                width += (e[e.size() - 1] - e[0]).real();
            }
            cut = gap > 1e-14L * width;
        }
        std::size_t product = compact ? 1 : 0;
        for (auto site : sites) {
            int d = model.model.sites[site.basis].dimension();
            dims.push_back(d);
            strides.push_back(int(product));
            product = product <= std::size_t(std::numeric_limits<int>::max()) / d ? product * d : 0;
        }
        if (product > cap) {
            if (cut)
                sparse_rank.emplace();
            product = 0;
        }
        direct.assign(product, -1);
        // Rank/tuple rows, energies, cut distances and traversal queues.
        const auto row_bytes =
            sizeof(Real) + 12 * sizeof(int) +
            (product ? 0 : sizeof(State) + 6 * sizeof(void *) + sites.size() * sizeof(int));
        const auto remaining = support_bytes - product * sizeof(int);
        auto check = [&] {
            if (limits.max_states && size() >= *limits.max_states)
                throw std::runtime_error(
                    compact ? "reachable local support exceeds max_states"
                            : "exhaustive local support exceeds max_states (full basis "
                              "required for trace, reference check or requested settings)");
            if (size() >= std::size_t(std::numeric_limits<int>::max()))
                throw std::overflow_error("local support exceeds the state index range");
            detail::check_support(size() + 1, row_bytes, remaining);
        };
        auto add_code = [&](int code) {
            int &row =
                sparse_rank ? sparse_rank->try_emplace(code, -1).first->second : direct.at(code);
            if (row == -1) {
                check();
                row = int(size());
                ranks.push_back(code);
            }
            return row;
        };
        auto add = [&](const State &x) {
            if (ranked()) {
                int code = 0;
                for (int i = 0; i < int(x.size()); ++i)
                    code += strides[i] * x[i];
                return add_code(code);
            }
            auto [it, newrow] = index.try_emplace(x, int(size()));
            if (newrow) {
                check();
                tuples.push_back(&it->first);
            }
            return it->second;
        };
        std::size_t full_size = 1;
        if (!compact) {
            for (int d : dims) {
                if (limits.max_states && full_size > *limits.max_states / d)
                    throw std::runtime_error(
                        "exhaustive local product exceeds max_states; full support required by "
                        "reference check, trace or requested settings");
                if (full_size > std::size_t(std::numeric_limits<int>::max()) / d)
                    throw std::overflow_error(
                        "exhaustive local product exceeds the state index range");
                full_size *= d;
            }
            // A trace needs the full square power history. Fail before even
            // enumerating the product tuples if the calculation cannot fit.
            if (thermal && 3 * sizeof(Complex) > thermal_bytes / full_size / full_size)
                throw std::length_error(
                    "local dense workspace estimate exceeds max_local_workspace_bytes");
            detail::check_support(full_size, row_bytes, remaining);
        }
        State state(sites.size());
        basis.states[0] = {add(state)};
        std::vector<int> offset(1);
        for (const auto &frame : model.frames)
            offset.push_back(offset.back() + int(frame.retained.size()));
        for (int i = 0; i < int(sites.size()); ++i) {
            int a = sites[i].basis, f = offset[a];
            if (sectors)
                for (int n : model.frames[a].retained) {
                    state[i] = n;
                    basis.states[1].push_back(add(state));
                    singles.push_back({i, n, f++});
                    state[i] = 0;
                }
        }
        if (sectors == 2)
            for (int i = 0; i < int(singles.size()); ++i)
                for (int j = i + 1; j < int(singles.size()); ++j) {
                    auto l = singles[i], r = singles[j];
                    if (l.site == r.site)
                        continue;
                    state[l.site] = l.level;
                    state[r.site] = r.level;
                    basis.states[2].push_back(add(state));
                    basis.pairs.emplace_back(i, j);
                    state[l.site] = state[r.site] = 0;
                }
        if (!compact) {
            const std::size_t size = full_size;
            for (std::size_t i = 1; i < size; ++i) {
                auto k = i;
                for (std::size_t a = 0; a < dims.size(); ++a) {
                    state[a] = int(k % dims[a]);
                    k /= dims[a];
                }
                add(state);
            }
        } else if (cut) {
            discover_vacuum(bonds, order, [&](int i, const Action &op, auto visit) {
                if (ranked())
                    act(i, op, [&](int x, Complex) { visit(add_code(x)); });
                else
                    op.apply(*tuples[i], [&](const State &x, Complex) { visit(add(x)); });
            });
            pre_filter_size = size();
        } else {
            // A cut in any contributing path is within floor(N/2) of at
            // least one retained endpoint. A measured operator costs zero.
            std::vector<std::array<int, 3>> distance;
            std::vector<std::array<std::vector<int>, 3>> queue(order / 2 + 1);
            auto visit = [&](int row, int cost, int layer) {
                if (distance.size() <= std::size_t(row))
                    distance.resize(row + 1, {order + 1, order + 1, order + 1});
                if (distance[row][layer] > cost) {
                    distance[row][layer] = cost;
                    queue[cost][layer].push_back(row);
                }
            };
            for (int i = 0; i < int(size()); ++i)
                visit(i, 0, 0);
            // At the midpoint of an even order both endpoints are
            // equally close. At least one half contains at most half
            // the allowed source insertions. Keep that half, including
            // both boundary states of any source acting at the cut.
            auto needed = [&](int cost, int layer) {
                return cost * 2 < order || (2 * layer <= insertions && cost * 2 == order);
            };
            auto expand = [&](int i, const Action &op, int cost, int layer) {
                if (direct.empty())
                    op.apply(*tuples[i],
                             [&](const State &x, Complex) { visit(add(x), cost, layer); });
                else
                    act(i, op, [&](int x, Complex) { visit(add_code(x), cost, layer); });
            };
            for (int k = 0; k <= order / 2; ++k)
                for (int layer = 0; layer <= insertions; ++layer)
                    for (size_t head = 0; head < queue[k][layer].size(); ++head) {
                        const int i = queue[k][layer][head];
                        if (distance[i][layer] != k)
                            continue;
                        // A coordinate ball need not be invariant. Give
                        // transitions inside a local representation cost
                        // zero at EVERY cut and probe layer. The growing
                        // queue closes the product without dense matrices.
                        if (basis.protected_shells) {
                            const auto &p = *model.representations;
                            State row(sites.size());
                            for (size_t t = 0; t < sites.size(); ++t)
                                row[t] = ranked() ? digit(ranks[i], t) : (*tuples[i])[t];
                            for (size_t t = 0; t < sites.size(); ++t) {
                                int a = sites[t].basis, old = row[t];
                                auto &members = p.packets[a][p.packet_of[a][old]].levels;
                                for (int x : members)
                                    if (x != old) {
                                        row[t] = x;
                                        visit(add(row), k, layer);
                                    }
                                row[t] = old;
                            }
                        }
                        if (layer < insertions && needed(k, layer + 1))
                            for (const auto &op : probes)
                                expand(i, op, k, layer + 1);
                        // At equal time the two operators are adjacent.
                        // Only their common intermediate row needs layer 1.
                        // Pass to layer 2 also with the identity as the
                        // second operator to cover each one-point mean.
                        if (equal_time && limits.selection_rules && layer == 1) {
                            if (needed(k, 2))
                                visit(i, k, 2);
                            continue;
                        }
                        if (needed(k + 1, layer))
                            for (const auto &op : bonds)
                                expand(i, op, k + 1, layer);
                    }
            pre_filter_size = size();
            if (!basis.protected_shells && !probes.empty() && limits.selection_rules &&
                (insertions == 1 || (insertions == 2 && !sectors))) {
                queue.clear();
                filter_sources(bonds, probes, order, insertions, sectors, distance);
            }
            for (auto d : distance)
                basis.distance.push_back(std::min({d[0], d[1], d[2]}));
        }
        energies.reserve(size());
        for (std::size_t j = 0; j < size(); ++j) {
            Real e = 0;
            for (std::size_t i = 0; i < sites.size(); ++i) {
                const auto &levels = model.frames[sites[i].basis].energies;
                int level = ranked() ? digit(ranks[j], i) : (*tuples[j])[i];
                e += (levels[level] - levels[0]).real();
            }
            energies.push_back(e);
        }
    }
    Sparse embed(std::span<const Action> actions, std::span<const int> columns = {}) const;
    Series assembled_vacuum_energy(std::span<const Action> actions);
    std::size_t vacuum_workspace() const;
    Series streamed_vacuum_energy(std::span<const Action> actions) const;
};

} // namespace glc::local_detail
