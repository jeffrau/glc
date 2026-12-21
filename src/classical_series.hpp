#pragma once
#include "compensated_sum.hpp"
#include "glc/expansions.hpp"
#include <algorithm>
#include <climits>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
#ifdef GLC_WITH_EXACT
#include <gmpxx.h>
#endif

namespace glc::classical {
using Powers = std::vector<unsigned>;
template <class T> using Row = std::vector<T>;
template <class T> using Matrix = std::vector<Row<T>>;
template <class T> using Poly = std::map<Powers, T>;
template <class T> using Channels = std::vector<Poly<T>>;

inline void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::invalid_argument("classical: " + msg);
}
inline std::size_t checked_product(std::size_t a, std::size_t b) {
    if (b && a > SIZE_MAX / b)
        throw std::overflow_error("classical workspace size overflow");
    return a * b;
}

struct Space {
    std::size_t limit, used = 0, peak = 0, largest_table = 0;
    void check(std::size_t count, std::size_t bytes, const char *where) {
        if (bytes && count > (limit - used) / bytes)
            throw std::runtime_error(std::string("classical ") + where +
                                     " exceeds workspace budget: requested " +
                                     std::to_string(count) + " x " + std::to_string(bytes) +
                                     " bytes with " + std::to_string(limit - used) + " bytes left");
        peak = std::max(peak, used + count * bytes);
    }
    void keep(std::size_t count, std::size_t bytes, const char *where) {
        check(count, bytes, where);
        used += count * bytes;
    }
};
template <class T> std::size_t storage(const T &x) {
#ifdef GLC_WITH_EXACT
    if constexpr (std::is_same_v<T, mpq_class>)
        return sizeof(T) + sizeof(mp_limb_t) * (2 + mpz_size(mpq_numref(x.get_mpq_t())) +
                                                mpz_size(mpq_denref(x.get_mpq_t())));
#endif
    return sizeof(x);
}
template <class T> std::size_t storage(const Row<T> &row) {
    std::size_t bytes = sizeof(row);
    for (auto &v : row)
        bytes += storage(v);
    return bytes;
}

template <class T> void accumulate(T &sum, T &error, const T &x) {
    if constexpr (std::is_same_v<T, Real>)
        detail::add_compensated(sum, error, x);
    else
        sum += x;
}

// Taylor polynomials in beta and the sources. Degree two stores the symmetric
// mixed terms once. Higher field derivatives have a single source.
template <class T> struct SeriesRing {
    int order, count, degree, width;
    std::size_t length;
    std::optional<std::map<std::pair<int,int>,int>> selected;
    SeriesRing(int p, int s, int k, Space &space, const ThermalPairs &pairs = {})
        : order(p), count(s), degree(k) {
        std::size_t w = pairs ? 1+s+pairs->size()
                              : s <= 1 ? 1 + s * k : 1 + s + checked_product(s, s + 1) / 2;
        if (pairs) {
            selected.emplace();
            for (auto [a,b] : *pairs)
                selected->emplace(std::make_pair(a+1,b+1),s+1+selected->size());
        }
        length = checked_product(w, p + 1);
        space.keep(length, 16 * sizeof(T), "source coefficients");
        require(length <= INT_MAX, "too many source coefficients");
        width = int(w);
    }
    Row<T> zero() const {
        return Row<T>(length);
    }
    Row<T> one() const {
        auto a = zero();
        a[0] = 1;
        return a;
    }
    int pair(int i, int j) const { // one-based source indices
        if (i > j)
            std::swap(i, j);
        if (selected) {
            auto it = selected->find({i,j});
            return it == selected->end() ? -1 : it->second;
        }
        return count + (j * (j - 1)) / 2 + i;
    }
    int combine(int i, int j) const {
        if (!i || !j)
            return i + j;
        if (count == 1 && !selected)
            return i + j <= degree ? i + j : -1;
        return i <= count && j <= count ? pair(i, j) : -1;
    }
    Row<T> multiply(const Row<T> &a, const Row<T> &b) const {
        auto c = zero(), error = zero();
        for (int i = 0; i < int(length); ++i)
            if (a[i] != 0)
                for (int j = 0; j < int(length) - i / width * width; ++j)
                    if (b[j] != 0) {
                        int k = combine(i % width, j % width);
                        if (k >= 0) {
                            int t = i / width * width + j / width * width + k;
                            accumulate<T>(c[t], error[t], a[i] * b[j]);
                        }
                    }
        for (std::size_t k = 0; k < length; ++k)
            c[k] += error[k];
        return c;
    }
    // Coefficients of exp(beta*f) one beta layer at a time.
    void lift(Row<T> &to, const Row<T> &from, int channel, const T &scale, int n) const {
        for (int i = 0; i < width; ++i)
            if (from[(n - 1) * width + i] != 0) {
                int j = combine(i, channel);
                if (j >= 0)
                    to[n * width + j] += from[(n - 1) * width + i] * scale / n;
            }
    }
    Row<T> function(const Row<T> &z, bool logarithm) const {
        require(z[0] == 1, "partition series has nonunit constant");
        auto x = z;
        x[0] = 0;
        auto result = logarithm ? zero() : one(), error = zero();
        auto power = x;
        for (int n = 1; n <= order; ++n) {
            T scale = -1;
            if (logarithm) {
                scale = 1;
                scale /= n;
            }
            if (!(n & 1))
                scale = -scale;
            for (std::size_t j = width; j < length; ++j)
                accumulate<T>(result[j], error[j], power[j] * scale);
            if (n < order)
                power = multiply(power, x);
        }
        for (std::size_t j = 0; j < length; ++j)
            result[j] += error[j];
        return result;
    }
};

inline unsigned add_power(unsigned a, unsigned b) {
    if (b > UINT_MAX - a)
        throw std::overflow_error("classical exponent overflow");
    return a + b;
}

template <class T> bool nonzero(const Row<T> &v) {
    return std::any_of(v.begin(), v.end(), [](const T &x) { return x != 0; });
}
template <class T> using Table = std::map<Powers, Row<T>>;

template <class T>
Row<T> &entry(Table<T> &table, const Powers &key, const SeriesRing<T> &ring, Space &space,
              const char *where) {
    auto iter = table.find(key);
    if (iter != table.end())
        return iter->second;
    space.keep(1, 128 + sizeof(unsigned) * key.size() + sizeof(T) * ring.length, where);
    space.largest_table = std::max(space.largest_table, table.size() + 1);
    return table.emplace(key, ring.zero()).first->second;
}

// Reduce each sign coordinate modulo two during multiplication. On a sign
// bond this produces cosh and -sinh directly, including field sources.
template <bool angular = false, class T>
Table<T> exponential(const Channels<T> &f, const Powers &signs, const SeriesRing<T> &ring,
                     Space &space) {
    Table<T> out;
    const Powers empty(signs.size());
    entry(out, empty, ring, space, "local/edge moments")[0] = 1;
    std::vector<Powers> active{empty};
    for (int n = 1; n <= ring.order && !active.empty(); ++n) {
        std::set<Powers> next;
        for (const auto &a : active) {
            const auto &from = out.at(a);
            for (int i = 0; i < int(f.size()); ++i)
                for (const auto &[b, c] : f[i]) {
                    if (c == 0)
                        continue;
                    Powers key(a);
                    if constexpr (angular) {
                        // Unsigned addition represents signed currents modulo
                        // 2^word. |m| <= order <= 32, so zero is unambiguous.
                        key[0] += b[0];
                        key[1] ^= b[1];
                        auto &to = entry(out, key, ring, space, "XY harmonics");
                        ring.lift(to, from, i, a[1] && b[1] ? -c : c, n);
                    } else {
                        for (std::size_t j = 0; j < a.size(); ++j)
                            key[j] = signs[j] ? (a[j] ^ b[j]) & 1 : add_power(a[j], b[j]);
                        auto &to = entry(out, key, ring, space, "local/edge moments");
                        ring.lift(to, from, i, c, n);
                    }
                    next.insert(key);
                }
        }
        active.clear();
        for (const auto &key : next) {
            auto &row = out.at(key);
            for (int i = 0; i < ring.width; ++i)
                if (row[n * ring.width + i] != 0) {
                    active.push_back(key);
                    break;
                }
        }
    }
    if constexpr (!std::is_same_v<T, Real>)
        for (auto &[key, v] : out)
            space.keep(1, storage(v) - sizeof(v) - v.size() * sizeof(T), "rational moments");
    return out;
}

template <class T> T bare(const Powers &a) {
    for (auto x : a)
        if (x & 1)
            return T(0);
    T v = 1;
    unsigned long denominator = a.size();
    for (auto x : a)
        for (unsigned j = 1; j < x; j += 2) {
            v *= j;
            v /= denominator;
            denominator += 2;
        }
    return v;
}

template <class T> struct SiteMoments {
    int n;
    Table<T> density;
    Row<T> inverse, log_z;
    Row<T> integral(const Powers &p, const SeriesRing<T> &ring) const {
        auto v = ring.zero(), error = ring.zero();
        for (const auto &[a, row] : density) {
            T factor;
            if (n == 1)
                factor = (a[0] & 1) == (p[0] & 1) ? 1 : 0;
            else {
                auto b = p;
                for (int j = 0; j < n; ++j)
                    b[j] = add_power(a[j], b[j]);
                factor = bare<T>(b);
            }
            if (factor != 0)
                for (std::size_t k = 0; k < v.size(); ++k)
                    accumulate<T>(v[k], error[k], row[k] * factor);
        }
        for (std::size_t k = 0; k < v.size(); ++k)
            v[k] += error[k];
        return v;
    }
    SiteMoments(int dim, Channels<T> f, const SeriesRing<T> &ring, Space &space) : n(dim) {
        Powers zero(n);
        // Remove the constant before the log. It cancels in every normalized moment.
        Row<T> shift;
        for (auto &q : f) {
            shift.push_back(q[zero]);
            q.erase(zero);
        }
        density = exponential(f, Powers(n, n == 1), ring, space);
        auto z = integral(zero, ring);
        inverse = ring.function(z, false);
        log_z = ring.function(z, true);
        // A second-order thermal susceptibility only needs the constant
        // of the spatial covariance. Its ring has no beta^1 layer.
        if (ring.order >= 1)
            for (std::size_t i = 0; i < shift.size(); ++i)
                log_z[ring.width + i] += shift[i];
        space.keep(1, storage(inverse) + storage(log_z), "site partition functions");
    }
    Row<T> normalized(const Powers &p, const SeriesRing<T> &ring) const {
        if (std::all_of(p.begin(), p.end(), [](unsigned v) { return !v; }))
            return ring.one();
        return ring.multiply(integral(p, ring), inverse);
    }
};

} // namespace glc::classical
