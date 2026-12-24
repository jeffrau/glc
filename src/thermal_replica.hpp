#pragma once
#include "formal.hpp"
#include "renyi_cuts.hpp"
#include <numeric>
#include <type_traits>

namespace glc::experimental::replica {
template <class R> using Polynomial = std::vector<R>;
template <class R> using Table = std::vector<Polynomial<R>>;
template <class T> using Rows = std::vector<std::vector<std::pair<int, T>>>;

// Products stay inside the connected components of H in the product basis.
// Store a full row only within its component. The partial trace below still
// adds contributions from *all* components to a given reduced entry.
struct Layout {
    std::vector<int> group, column, width;
    std::vector<std::size_t> offset;
    std::size_t entries = 0;
    int largest = 0;

    template <class T>
    Layout(const Rows<T> &h, bool split)
        : group(h.size()), column(h.size()), width(h.size()), offset(h.size()) {
        const int d = int(h.size());
        std::vector<int> rank(d);
        if (split) {
            std::iota(group.begin(), group.end(), 0);
            auto root = [&](int i) {
                while (group[i] != i) {
                    group[i] = group[group[i]];
                    i = group[i];
                }
                return i;
            };
            for (int i = 0; i < d; ++i)
                for (auto &[j, x] : h[i]) {
                    if (x == T{})
                        continue;
                    int a = root(i), b = root(j);
                    if (a != b) {
                        if (rank[a] < rank[b])
                            std::swap(a, b);
                        group[b] = a;
                        if (rank[a] == rank[b])
                            ++rank[a];
                    }
                }
            for (int i = 0; i < d; ++i)
                group[i] = root(i);
        }
        for (int i = 0; i < d; ++i)
            column[i] = width[group[i]]++;
        for (int i = 0; i < d; ++i) {
            offset[i] = entries;
            entries += width[group[i]];
            largest = std::max(largest, width[group[i]]);
        }
    }
};

inline std::vector<int> addresses(const Basis &basis, Mask mask) {
    std::vector<int> rows{0};
    for (int i = 0; i < int(basis.dims.size()); ++i) {
        if (!(mask & (Mask(1) << i)))
            continue;
        const std::size_t n = rows.size();
        rows.resize(n * basis.dims[i]);
        for (int s = 1; s < basis.dims[i]; ++s)
            for (std::size_t j = 0; j < n; ++j)
                rows[s * n + j] = rows[j] + s * basis.strides[i];
    }
    return rows;
}

// R_X = tr_complement exp(-beta H), with every trace normalized by dimension.
// Its constant is I. To order m, tr_X R_X^q needs the ordinary partition
// series through m, but reduced operators only through m-1. No replica space.
// T stores scaled powers, S accumulates entries, R is the series coefficient.
template <class T, class S, class R> class Powers {
    static constexpr bool numeric = std::is_same_v<T, Complex>;
    using Element = std::conditional_t<numeric, Complex, R>;
    using Matrices = std::vector<std::vector<Element>>;
    const Layout &layout;
    const int n;
    std::vector<std::vector<T>> power;
    Polynomial<R> denominator;

    static R real(const S &x) {
        if constexpr (numeric)
            return x.real();
        else
            return R(x);
    }

    static R product(const S &x, const S &y) {
        if constexpr (numeric)
            return (x * y).real();
        else
            return R(x * y);
    }

    // For q>2, form powers of U=R_X-I by truncated matrix convolution.
    // Trace the last factor directly. Share each power across all indices.
    void higher(Table<R> &moments, const Matrices &u, int d) const {
        auto prev = u;
        const std::size_t size = std::size_t(d) * d;
        for (int j = 3; j < int(moments.size()); ++j) {
            Matrices next(n, std::vector<Element>(size));
            for (int k = j - 1; k < n; ++k)
                for (int t = j - 2; t < k; ++t)
                    for (int i = 0; i < d; ++i)
                        for (int b = 0; b < d; ++b) {
                            const auto &x = prev[t][std::size_t(i) * d + b];
                            if (x == Element{})
                                continue;
                            for (int a = 0; a < d; ++a)
                                next[k][std::size_t(i) * d + a] +=
                                    x * u[k - t][std::size_t(b) * d + a];
                        }
            for (int k = j; k <= n; ++k) {
                Element trace{};
                for (int t = j - 1; t < k; ++t)
                    for (int i = 0; i < d; ++i)
                        for (int b = 0; b < d; ++b)
                            trace +=
                                next[t][std::size_t(i) * d + b] * u[k - t][std::size_t(b) * d + i];
                if constexpr (numeric)
                    moments[j][k] = trace.real() / d;
                else
                    moments[j][k] = trace / d;
            }
            prev = std::move(next);
        }
    }

    Table<R> moments(const Basis &basis, Mask mask, int degree) const {
        const auto keep = addresses(basis, mask), env = addresses(basis, ~mask);
        const int d = int(keep.size()), b = int(env.size());
        Table<R> result(degree + 1, Polynomial<R>(n + 1));
        Matrices u;
        if (degree > 2)
            u.assign(n, std::vector<Element>(std::size_t(d) * d));

        // Only an entry at a time for the purity. Delay all divisions and
        // use wide accumulators even when the stored powers fit machine words.
        std::vector<S> entry(n);
        std::vector<std::vector<S>> gram(n, std::vector<S>(n));
        for (int i = 0; i < d; ++i)
            for (int j = 0; j <= i; ++j) {
                bool active = false;
                for (int base : env) {
                    const int a = base + keep[i], c = base + keep[j];
                    if (layout.group[a] != layout.group[c])
                        continue;
                    if (!active) {
                        std::fill(entry.begin(), entry.end(), S{});
                        active = true;
                    }
                    const std::size_t pos = layout.offset[a] + layout.column[c];
                    for (int t = 1; t < n; ++t)
                        entry[t] += power[t][pos];
                }
                if (!active)
                    continue;
                for (int t = 1; t < n; ++t) {
                    if (entry[t] == S{})
                        continue;
                    if (!u.empty()) {
                        Element v = Element(entry[t]) / (denominator[t] * b);
                        u[t][std::size_t(i) * d + j] = v;
                        if constexpr (numeric)
                            u[t][std::size_t(j) * d + i] = std::conj(v);
                        else
                            u[t][std::size_t(j) * d + i] = v;
                    }
                    for (int r = t; r + t <= n; ++r) {
                        if constexpr (numeric)
                            gram[t][r] +=
                                (std::conj(entry[t]) * entry[r]).real() * (i == j ? 1 : 2);
                        else
                            gram[t][r] += entry[t] * entry[r] * (i == j ? 1 : 2);
                    }
                }
            }
        for (int t = 1; t <= n / 2; ++t)
            for (int r = t; r + t <= n; ++r)
                result[2][t + r] += real(gram[t][r]) * (t == r ? 1 : 2) /
                                    (denominator[t] * denominator[r] * b * b * d);
        if (!u.empty())
            higher(result, u, d);
        return result;
    }

  public:
    Polynomial<R> z;
    Powers(const Layout &l, const Rows<T> &h, int order, const R &scale)
        : layout(l), n(order), power(n), denominator(n + 1), z(n + 1) {
        const int d = int(h.size());
        denominator[0] = z[0] = 1;
        for (int t = 1; t <= n; ++t)
            denominator[t] = denominator[t - 1] * scale * t;
        for (int k = 1; k < n; ++k) {
            auto &v = power[k];
            v.resize(layout.entries);
            S trace{};
            for (int i = 0; i < d; ++i) {
                T *row = v.data() + layout.offset[i];
                for (const auto &[j, x] : h[i]) {
                    if (k == 1)
                        row[layout.column[j]] += x;
                    else {
                        const T *source = power[k - 1].data() + layout.offset[j];
                        for (int b = 0; b < layout.width[layout.group[i]]; ++b)
                            row[b] += x * source[b];
                    }
                }
                trace += row[layout.column[i]];
            }
            z[k] = real(trace) / (denominator[k] * d);
        }
        R last{};
        for (int i = 0; i < d; ++i)
            for (const auto &[j, x] : h[i])
                last += product(S(x), S(power[n - 1][layout.offset[j] + layout.column[i]]));
        z[n] = last / (denominator[n] * d);
    }

    Table<R> information(const Basis &basis, Mask mask, const std::vector<int> &indices) const {
        const int degree = std::min(n, *std::max_element(indices.begin(), indices.end()));
        const auto log_z = formal::unit_log(z);
        Table<R> out(indices.size(), Polynomial<R>(n + 1));
        for (std::size_t i = 0; i < indices.size(); ++i) {
            R qk = 1;
            for (int k = 1; k <= n; ++k) {
                qk *= indices[i];
                out[i][k] = log_z[k] * (qk + indices[i]);
            }
        }
        for (Mask side : {mask, ~mask}) {
            const auto values = moments(basis, side, degree);
            for (std::size_t i = 0; i < indices.size(); ++i) {
                const int q = indices[i];
                Polynomial<R> p(n + 1);
                p[0] = 1;
                for (int k = 1; k <= n; ++k)
                    p[k] = q * z[k]; // tr_X U = Z - 1
                R binomial = q;
                for (int j = 2; j <= std::min(q, degree); ++j) {
                    binomial = binomial * (q - j + 1) / j;
                    for (int k = j; k <= n; ++k)
                        p[k] += binomial * values[j][k];
                }
                const auto log_p = formal::unit_log(p);
                for (int k = 1; k <= n; ++k)
                    out[i][k] -= log_p[k];
            }
        }
        for (std::size_t i = 0; i < indices.size(); ++i)
            for (auto &x : out[i])
                x /= (indices[i] - 1);
        return out;
    }
};
} // namespace glc::experimental::replica
