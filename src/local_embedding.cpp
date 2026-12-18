#include "local_space.hpp"
#include <numeric>
#include <type_traits>

namespace glc::local_detail {
namespace {
// Count distinct coordinates before allocating the compressed matrix.
// Forward columns and transposed rows cover disjoint sets of columns.
// Projected transitions, including collisions, arrive in input order.
struct Assembly {
    const Space &s;
    std::span<const Action> actions;
    std::span<const int> selected;
    int forward;
    std::vector<int> counts, seen;
    std::size_t total = 0;
    bool real = true;

    template <class F> void columns(F visit) const {
        if (selected.empty()) {
            for (int col = 0; col < forward; ++col)
                visit(col);
        } else {
            for (int col : selected)
                visit(col);
        }
    }
    template <class F> void incoming(F emit) const {
        if (!s.vacuum)
            return;
        for (int row : s.vacuum->rows)
            for (const auto &op : s.vacuum->reverse.ops)
                s.projected(row, op, [&](int col, Complex z) {
                    if (col >= forward)
                        emit(row, col, z);
                });
    }
    Assembly(const Space &space, std::span<const Action> ops, std::span<const int> subset = {})
        : s(space), actions(ops), selected(subset),
          forward(s.vacuum ? (s.vacuum->order ? s.vacuum->forward[(s.vacuum->order - 1) / 2] : 0)
                           : int(s.size())) {
        int last = -1;
        for (int col : selected) {
            if (col <= last || col >= forward)
                throw std::logic_error("unordered local sparse columns");
            last = col;
        }
        detail::check_support(s.size(), 2 * sizeof(int), s.support_bytes);
        counts.resize(s.size());
        seen.assign(s.size(), -1);
        // Fail during counting as soon as even the smallest possible
        // representation would exceed the budget. Check the actual type
        // and the complete scratch space again before allocating.
        const auto bytes = sizeof(int) + (s.vacuum ? sizeof(Real) : sizeof(Complex));
        const auto limit =
            std::min(s.support_bytes / bytes, std::size_t(std::numeric_limits<int>::max()));
        auto count = [&](int col) {
            if (++total > limit)
                detail::check_sparse_size(total, bytes, s.support_bytes);
            ++counts[col];
        };
        columns([&](int col) {
            for (const auto &op : actions)
                s.projected(col, op, [&](int row, Complex z) {
                    real &= z.imag() == 0;
                    if (seen[row] != col) {
                        seen[row] = col;
                        count(col);
                    }
                });
        });
        if (s.vacuum) {
            std::fill(seen.begin(), seen.end(), -1);
            incoming([&](int row, int col, Complex z) {
                real &= z.imag() == 0;
                if (seen[col] != row) {
                    seen[col] = row;
                    count(col);
                }
            });
        }
    }
    template <class Scalar> Eigen::SparseMatrix<Scalar> fill() {
        using Entry = std::pair<int, Scalar>;
        const int d = int(s.size());
        const int longest =
            forward ? *std::max_element(counts.begin(), counts.begin() + forward) : 0;
        // Count buffers, column starts and the largest coalesced column
        // are live at the same time as the matrix.
        auto budget = s.support_bytes;
        auto reserve = [&](std::size_t n, std::size_t bytes) {
            detail::check_support(n, bytes, budget);
            budget -= n * bytes;
        };
        reserve(3 * s.size() + 1, sizeof(int));
        reserve(longest, sizeof(Entry));
        detail::check_sparse_size(total, sizeof(Scalar) + sizeof(int), budget);
        Eigen::SparseMatrix<Scalar> out(d, d);
        out.resizeNonZeros(int(total));
        auto *start = out.outerIndexPtr();
        start[0] = 0;
        std::partial_sum(counts.begin(), counts.end(), start + 1);
        auto *index = out.innerIndexPtr();
        auto *value = out.valuePtr();
        auto scalar = [](Complex z) -> Scalar {
            if constexpr (std::is_same_v<Scalar, Real>)
                return z.real();
            else
                return z;
        };
        std::vector<Entry> column;
        column.reserve(longest);
        std::fill(seen.begin(), seen.end(), -1);
        columns([&](int col) {
            column.clear();
            for (const auto &op : actions)
                s.projected(col, op, [&](int row, Complex z) {
                    int &slot = seen[row];
                    if (slot < 0) {
                        slot = int(column.size());
                        column.emplace_back(row, scalar(z));
                    } else
                        column[slot].second += scalar(z);
                });
            if (int(column.size()) != counts[col])
                throw std::logic_error("inconsistent local sparse column count");
            std::sort(column.begin(), column.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });
            int p = start[col];
            for (const auto &[row, z] : column) {
                seen[row] = -1;
                index[p] = row;
                value[p++] = z;
            }
        });
        // Incoming rows are visited in increasing order. Reuse the counts
        // as cursors and merge consecutive hits on the same coordinate.
        if (s.vacuum) {
            for (int i = forward; i < d; ++i)
                counts[i] = start[i];
            incoming([&](int row, int col, Complex z) {
                int &p = counts[col];
                if (p > start[col] && index[p - 1] == row)
                    value[p - 1] += scalar(z);
                else {
                    if (p >= start[col + 1])
                        throw std::logic_error("inconsistent local sparse row count");
                    index[p] = row;
                    value[p++] = scalar(z);
                }
            });
            for (int i = forward; i < d; ++i)
                if (counts[i] != start[i + 1])
                    throw std::logic_error("incomplete local sparse column");
        }
        return out;
    }
};
} // namespace

Sparse Space::embed(std::span<const Action> actions, std::span<const int> columns) const {
    if (vacuum)
        throw std::logic_error("vacuum energy support cannot embed general operators");
    return Assembly(*this, actions, columns).fill<Complex>();
}

Series Space::assembled_vacuum_energy(std::span<const Action> actions) {
    if (!vacuum)
        throw std::logic_error("missing vacuum energy cut");
    const int order = vacuum->order;
    // The central edge of an odd walk is covered by the forward columns.
    // Assembly requires the remaining rows in increasing matrix order.
    vacuum->rows.resize(order / 2 ? vacuum->returning[order / 2 - 1] : 0);
    std::sort(vacuum->rows.begin(), vacuum->rows.end());
    Assembly plan(*this, actions);
    auto solve = [&](const auto &v) {
        release_lookup();
        vacuum.reset();
        return projected_ground_energy(energies, v, order, support_bytes);
    };
    if (plan.real)
        return solve(plan.fill<Real>());
    return solve(plan.fill<Complex>());
}
} // namespace glc::local_detail
