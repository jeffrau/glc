#pragma once
#include "bloch_operator.hpp"
#include "finite_kernels.hpp"

namespace glc::bloch_detail {
// Small blocks have a short retained dimension. Four independent sums
// keep partial products local, including when the degree or width is odd.
// Each individual sum still visits its inner dimension in increasing order.
// Waves are row-major. A simple transpose of the loop order makes the inner
// dimension of the retained (column-major) matrix contiguous as well.
inline constexpr int tile_width_limit = 32;
inline constexpr int gather_degree_limit = 32;

template <class T, class Source, class Factor>
inline void four_sums(Eigen::Index n, Source source, Factor factor, T *out) {
    T a{}, b{}, c{}, d{};
    for (Eigen::Index j = 0; j < n; ++j) {
        const auto x = source(j);
        const T z = factor(j);
        a += z * x[0];
        b += z * x[1];
        c += z * x[2];
        d += z * x[3];
    }
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
}

template <class T, class Dense>
void fold_rows(Wave<T> &rhs, const Wave<T> &wave, const Dense &block, int first, int end) {
    const Eigen::Index depth = block.rows(), width = block.cols();
    for (int i = first; i < end; ++i) {
        const auto *x = wave.data() + i * depth;
        auto *y = rhs.data() + i * width;
        Eigen::Index col = 0;
        for (; col + 3 < width; col += 4) {
            const auto *u = block.data() + col * depth;
            T a{}, b{}, c{}, d{};
            for (Eigen::Index j = 0; j < depth; ++j) {
                const auto z = x[j];
                a += z * u[j];
                b += z * u[j + depth];
                c += z * u[j + 2 * depth];
                d += z * u[j + 3 * depth];
            }
            y[col] -= a;
            y[col + 1] -= b;
            y[col + 2] -= c;
            y[col + 3] -= d;
        }
        for (; col < width; ++col) {
            const auto *u = block.data() + col * depth;
            T sum{};
            for (Eigen::Index j = 0; j < depth; ++j)
                sum += x[j] * u[j];
            y[col] -= sum;
        }
    }
}

template <class T, class Dense>
void real_gram(Dense &product, const Wave<T> &a, const Wave<T> &b, int shared) {
    static_assert(std::is_same_v<T, Real>);
    const auto left = a.cols(), right = b.cols();
    for (Eigen::Index j = 0; j < right; ++j) {
        Eigen::Index i = 0;
        for (; i + 3 < left; i += 4)
            four_sums(
                shared, [&](auto t) { return a.data() + t * left + i; },
                [&](auto t) { return b.data()[t * right + j]; }, &product(i, j));
        for (; i < left; ++i) {
            T sum{};
            for (int t = 0; t < shared; ++t)
                sum += a.data()[t * left + i] * b.data()[t * right + j];
            product(i, j) = sum;
        }
    }
}

// On an exactly real symmetric block the transpose is available from the
// original compressed columns. Restore source order after the distance sort.
// The caller has bounded every column degree during the parity walk.
struct incoming {
    int row;
    Real weight;
};
inline void gather(const Operator &op, std::span<const int> output, std::span<const int> index,
                   const Wave<Real> &x, Wave<Real> &y, std::span<incoming> buffer) {
    const auto width = x.cols();
    for (Eigen::Index row = 0; row < y.rows(); ++row) {
        int n = 0;
        op.column(output[row], [&](int j, Complex value) {
            if (index[j] < x.rows())
                buffer[n++] = {index[j], value.real()};
        });
        for (int k = 1; k < n; ++k) {
            auto item = buffer[k];
            int j = k;
            while (j && buffer[j - 1].row > item.row) {
                buffer[j] = buffer[j - 1];
                --j;
            }
            buffer[j] = item;
        }
        auto *dest = y.data() + row * width;
        Eigen::Index col = 0;
        for (; col + 3 < width; col += 4)
            four_sums(
                n, [&](auto k) { return x.data() + buffer[k].row * width + col; },
                [&](auto k) { return buffer[k].weight; }, dest + col);
        for (; col < width; ++col) {
            Real sum{};
            for (int k = 0; k < n; ++k)
                sum += x.data()[buffer[k].row * width + col] * buffer[k].weight;
            dest[col] = sum;
        }
    }
}

// One selection per compact component, shared by the graded and ungraded
// recurrences. No inverse-metric or parity assumption enters these products.
template <class T> class wave_products {
    site_steps *stats;
    bool tiled;
    std::vector<incoming> scratch;
    bool recorded_tile = false, recorded_gather = false;

    void record_tile() {
        if (!recorded_tile) {
            ++stats->tiled;
            recorded_tile = true;
        }
    }

  public:
    wave_products(const Operator &v, bool compact, int rows, int count, std::size_t order)
        : stats(v.steps),
          tiled(compact && stats && std::is_same_v<T, long double> && rows > count && count >= 2 &&
                count <= tile_width_limit && order >= 3) {
        if (!tiled || !stats->exact_adjoint || count < 4)
            return;
        // Parent columns also bound the number of entries in a component.
        // The degree cap bounds the cost of restoring source order.
        int degree = 0;
        for (int i = 0; i < rows; ++i) {
            int col = v.states.empty() ? i : v.states[i];
            int entries = v.v.isCompressed()
                              ? v.v.outerIndexPtr()[col + 1] - v.v.outerIndexPtr()[col]
                              : v.v.innerNonZeroPtr()[col];
            if (entries > gather_degree_limit)
                return;
            degree = std::max(degree, entries);
        }
        if (std::size_t(degree) <= stats->scratch_bytes / sizeof(incoming))
            scratch.resize(degree);
    }

    bool try_gather(const Operator &v, std::span<const int> output, std::span<const int> index,
                    const Wave<T> &previous, Wave<T> &rhs) {
        if constexpr (std::is_same_v<T, Real> && std::is_same_v<T, long double>) {
            // Retain scatter for a narrow column group or a rapidly growing shell.
            if (!scratch.empty() && rhs.cols() >= 4 && rhs.rows() > 0 &&
                rhs.rows() - previous.rows() <= previous.rows()) {
                gather(v, output, index, previous, rhs, scratch);
                if (!recorded_gather) {
                    ++stats->gathered;
                    recorded_gather = true;
                }
                return true;
            }
        }
        return false;
    }

    template <class Dense>
    void fold(Wave<T> &rhs, const Wave<T> &wave, const Dense &block, int retained) {
        const auto shared = std::min(rhs.rows(), wave.rows());
        if (tiled) {
            // The retained rows were already extracted. Folded terms there
            // vanish since the lower-order waves have zero retained rows.
            if (shared > retained) {
                fold_rows(rhs, wave, block, retained, int(shared));
                record_tile();
            }
        } else {
            rhs.topRows(shared).noalias() -= wave.topRows(shared) * block;
        }
    }

    template <class Dense> Dense gram(const Wave<T> &a, const Wave<T> &b) {
        int shared = int(std::min(a.rows(), b.rows()));
        if constexpr (std::is_same_v<T, Real> && std::is_same_v<T, long double>) {
            if (tiled && shared) {
                Dense out(a.cols(), b.cols());
                real_gram(out, a, b, shared);
                record_tile();
                return out;
            }
        }
        return a.topRows(shared).adjoint() * b.topRows(shared);
    }
};
} // namespace glc::bloch_detail
