#include "exact.hpp"
#include "formal.hpp"
#include <numeric>
#include <optional>
namespace glc::exact {
std::map<std::string, Poly> observables(const Plan &p, const Weight &w) {
    std::map<std::string, Poly> output;
    if (!p.thermal) {
        output["energy"] = w.c[0];
        if (p.source)
            output["observable"] = w.c[1];
        return output;
    }
    output["log_partition"] = w.c[0];
    if (p.field_order > 2) {
        Z factorial = 1;
        for (size_t j = 1; j <= p.field_order; ++j) {
            factorial *= j;
            auto &row = output["field_derivative_" + std::to_string(j)];
            for (const auto &v : w.c[j])
                row.push_back(v * factorial);
        }
    }
    for (size_t k = 0; k <= p.order; ++k) {
        Q c = w.c[0][k];
        output["entropy_over_kB"].push_back((1 - long(k)) * c);
        output["heat_capacity_over_kB"].push_back(long(k) * (long(k) - 1) * c);
        if (k == 0)
            continue;
        output["energy"].push_back(-long(k) * c);
        if (p.source) {
            output["observable"].push_back(w.c[1][k]);
            output["susceptibility"].push_back(2 * w.c[2][k]);
        }
    }
    return output;
}

namespace {
using Moments = std::vector<std::vector<Z>>;

// An open XX path is a free-fermion chain. In a fixed site ordering
// the nearest-neighbour strings cancel. Tr(h)=0, so log(Z/2^L) is the
// one-particle trace of log cosh(beta h/2). This is a finite-cluster
// identity, independent of any infinite-chain coefficient formula.
std::optional<Weight> xx_path(const Plan &p, const Prepared &inv, const Cluster &c,
                              const Basis &basis, Stats &stats) {
    if (p.source || !p.limits.thermal_half_powers || basis.sites.size() != c.size() + 1)
        return {};
    size_t n = basis.sites.size();
    std::vector<std::vector<std::pair<size_t, Q>>> rows(n);
    Z scale = 1;
    for (auto &inst : c) {
        auto &term = inv.terms[inst.term];
        if (term.model_bond < 0)
            return {};
        auto &h = p.edges[term.model_bond].h;
        if (h[0] != h[1] || h[2] != 0)
            return {};
        auto locate = [&](Site s) { return basis.index({s.cell + inst.origin, s.basis}); };
        int i = locate(term.sites[0]), j = locate(term.sites[1]);
        Q hop = h[0] / 4;
        include_denominator(scale, hop);
        rows[i].emplace_back(j, hop);
        rows[j].emplace_back(i, hop);
        if (rows[i].size() > 2 || rows[j].size() > 2)
            return {};
    }
    stats.block = n;
    stats.xx_path = true;
    // Return the full finite-path log Z here. Only the connected weight
    // vanishes below twice the path length. The driver still has to cancel
    // the lower powers from proper subpaths, even in a model with fields.
    Weight result(p.order);
    Poly cosh(p.order + 1);
    cosh[0] = 1;
    for (size_t k = 2; k <= p.order; k += 2)
        cosh[k] = cosh[k - 2] / (k * (k - 1));
    auto coefficients = formal::unit_log(cosh);
    std::vector<Z> traces(p.order + 1);
    size_t width = bits(scale);
    for (auto &row : rows)
        for (auto &[j, q] : row)
            width = std::max(width, bits(scaled(q, scale)));
    reserve_workspace(p, stats, 2 * n + p.order + 1, 64 + (width + 2) * p.order / 8);
    for (size_t start = 0; start < n; ++start) {
        std::vector<Z> v(n), next(n);
        v[start] = 1;
        for (size_t k = 2; k <= p.order; k += 2) {
            for (size_t i = 0; i < n; ++i) {
                next[i] = 0;
                for (auto &[j, q] : rows[i])
                    next[i] += scaled(q, scale) * v[j];
                traces[k] += next[i] * next[i];
            }
            v.swap(next);
        }
    }
    Z den = 1;
    for (size_t k = 2; k <= p.order; k += 2) {
        den *= scale * scale;
        result.c[0][k] = coefficients[k] * ratio(traces[k], den);
        stats.integer_bits = std::max(stats.integer_bits, bits(traces[k]));
    }
    return result;
}

// Construct -aH and +aQ directly. Bit 0 is up. Combine coincident
// transitions before finding invariant components, including source edges.
Rows operators(const Plan &p, const Prepared &inv, const Cluster &c, const Basis &basis, Z &scale,
               Stats &stats) {
    struct Local {
        int bit, other;
        std::array<Q, 4> h, q;
    };
    std::vector<Local> terms;
    for (auto inst : c) {
        auto &t = inv.terms[inst.term];
        auto stride = [&](Site s) {
            return basis.strides.at(basis.index({inst.origin + s.cell, s.basis}));
        };
        if (t.model_bond < 0) {
            auto &v = p.vertices[t.sites[0].basis];
            terms.push_back({stride(t.sites[0]), 0, v.h, v.q});
        } else {
            auto &e = p.edges[t.model_bond];
            auto pair = [](const XYZ &j) -> std::array<Q, 4> {
                return {j[2] / 4, (j[0] - j[1]) / 4, (j[0] + j[1]) / 4, -j[2] / 4};
            };
            terms.push_back({stride(t.sites[0]), stride(t.sites[1]), pair(e.h), pair(e.q)});
        }
        for (auto &q : terms.back().h)
            include_denominator(scale, q);
        for (auto &q : terms.back().q)
            include_denominator(scale, q);
    }
    reserve_workspace(p, stats, basis.size, sizeof(std::vector<Step>) + 16);
    Rows rows(basis.size);
    for (int i = 0; i < basis.size; ++i) {
        std::map<int, std::pair<Q, Q>> row;
        for (auto &t : terms) {
            int parity = bool(i & t.bit) != bool(i & t.other);
            auto &d = row[i];
            d.first -= t.h[3 * parity];
            d.second += t.q[3 * parity];
            auto &off = row[i ^ t.bit ^ t.other];
            off.first -= t.h[1 + parity];
            off.second += t.q[1 + parity];
        }
        for (auto &[j, op] : row)
            if (op.first != 0 || op.second != 0) {
                Step step{j, scaled(op.first, scale), scaled(op.second, scale)};
                reserve_workspace(p, stats, 1,
                                  2 * sizeof(Step) + 64 + (bits(step.a) + bits(step.b)) / 8);
                rows[i].push_back(std::move(step));
            }
    }
    return rows;
}

#ifdef __SIZEOF_INT128__
// Conversion happens once per accumulated moment, outside the column loop.
// The signed bound is strictly below 2^127, including for negative moments.
Z wide_integer(__int128_t x) {
    __uint128_t magnitude = x < 0 ? -x : x;
    Z value;
    mpz_import(value.get_mpz_t(), 1, 1, sizeof(magnitude), 0, 0, &magnitude);
    return x < 0 ? -value : value;
}
#endif

// Stream a column of the identity at a time. Each recurrence layer
// stores the ordinary s coefficients of (A+sB)^k. Symmetry gives both
// even and odd moments as successive column inner products.
template <class T, class Sum = T>
Moments trace_columns(const Plan &p, const std::vector<std::vector<Hop<T>>> &rows, Stats &stats,
                      size_t max_width) {
    size_t powers = p.source ? p.field_order + 1 : 1;
    using Columns = std::vector<std::vector<T>>;
    std::vector<std::vector<Sum>> moments(powers, std::vector<Sum>(p.order + 1));
    moments[0][0] = rows.size();
    std::vector<int> index(rows.size(), -1);
    const auto setup = stats.workspace;
    for (size_t seed = 0; seed < rows.size(); ++seed) {
        if (index[seed] != -1)
            continue;
        std::vector<int> block{int(seed)};
        index[seed] = 0;
        if (!p.limits.sector_blocks) {
            block.resize(rows.size());
            std::iota(block.begin(), block.end(), 0);
            std::iota(index.begin(), index.end(), 0);
        } else {
            for (size_t i = 0; i < block.size(); ++i)
                for (auto &step : rows[block[i]])
                    if (index[step.col] < 0) {
                        index[step.col] = int(block.size());
                        block.push_back(step.col);
                    }
        }
        auto d = block.size();
        if (d > stats.block) {
            stats.block = d;
            stats.workspace = setup;
            reserve_workspace(p, stats, powers * (2 * d + p.order + 1),
                              sizeof(Z) + 64 + (p.order * max_width + 64) / 8);
        }
        for (size_t start = 0; start < d; ++start) {
            Columns v(powers, std::vector<T>(d)), next = v;
            v[0][start] = 1;
            bool half = p.limits.thermal_half_powers;
            for (size_t k = 1; k <= (half ? (p.order + 1) / 2 : p.order); ++k) {
                for (size_t j = 0; j < powers; ++j) {
                    for (size_t i = 0; i < d; ++i) {
                        auto &x = next[j][i];
                        x = 0;
                        for (auto &step : rows[block[i]]) {
                            auto col = index[step.col];
                            x += step.a * v[j][col];
                            if (j)
                                x += step.b * v[j - 1][col];
                        }
                    }
                }
                for (size_t j = 0; j < powers; ++j) {
                    if (!half)
                        moments[j][k] += next[j][start];
                    else
                        for (size_t r = 0; r <= j; ++r)
                            for (size_t i = 0; i < d; ++i) {
                                // Promote before multiplication for the wide accumulator.
                                const Sum &x = next[r][i];
                                moments[j][2 * k - 1] += x * v[j - r][i];
                                if (2 * k <= p.order)
                                    moments[j][2 * k] += x * next[j - r][i];
                            }
                }
                v.swap(next);
            }
        }
    }
    if constexpr (std::is_same_v<T, Z>)
        return moments;
    else {
        Moments result;
        for (auto &m : moments) {
#ifdef __SIZEOF_INT128__
            if constexpr (std::is_same_v<Sum, __int128_t>) {
                auto &target = result.emplace_back();
                for (auto x : m)
                    target.push_back(wide_integer(x));
            } else
#endif
                result.emplace_back(m.begin(), m.end());
        }
        return result;
    }
}
Moments trace(const Plan &p, const Rows &rows, Stats &stats) {
    // Let M=|A|+|B| and r_i be its row sums. A contraction through
    // order k is bounded by the total weight of all length-k walks in M.
    // M is symmetric, so the length-2 weight is sum_i r_i^2. Each further
    // step increases that bound by at most R=max(1,max_i r_i). Include d
    // for the identity. Integral weights give sum_i r_i <= sum_i r_i^2.
    Z r = 1, two_steps = 0;
    for (auto &row : rows) {
        Z sum = 0;
        for (auto &step : row)
            sum += abs(step.a) + abs(step.b);
        two_steps += sum * sum;
        if (sum > r)
            r = sum;
    }
    Z bound = two_steps;
    for (size_t i = 2; i < p.order; ++i)
        bound *= r;
    if (bound < rows.size())
        bound = rows.size();
    stats.trace_bound_bits = bits(bound);
    bool narrow_sum = mpz_fits_slong_p(bound.get_mpz_t());
#ifdef __SIZEOF_INT128__
    if (!narrow_sum && !p.force_gmp && p.limits.thermal_half_powers && bits(bound) <= 127) {
        // Each entry (including a partial row update) is at most R^k.
        // Only the final contractions then need the wider arithmetic.
        Z column_bound;
        mpz_pow_ui(column_bound.get_mpz_t(), r.get_mpz_t(), (p.order + 1) / 2);
        stats.wide_sum = mpz_fits_slong_p(column_bound.get_mpz_t());
    }
#endif
    if (!p.force_gmp && (narrow_sum || stats.wide_sum)) {
        stats.fixed_width = true;
        reserve_workspace(p, stats, rows.size(), sizeof(std::vector<Hop<long>>));
        std::vector<std::vector<Hop<long>>> narrow(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            reserve_workspace(p, stats, rows[i].size(), sizeof(Hop<long>));
            narrow[i].reserve(rows[i].size());
            for (auto &step : rows[i])
                narrow[i].push_back({step.col, step.a.get_si(), step.b.get_si()});
        }
#ifdef __SIZEOF_INT128__
        if (stats.wide_sum)
            return trace_columns<long, __int128_t>(p, narrow, stats, bits(r));
#endif
        return trace_columns(p, narrow, stats, bits(r));
    }
    return trace_columns(p, rows, stats, bits(r));
}
} // namespace
Rows thermal_rows(const Plan &p, const Prepared &inv, const Cluster &c, const Basis &basis,
                  Z &scale, Stats &stats) {
    return operators(p, inv, c, basis, scale, stats);
}

Weight thermal(const Plan &p, const Prepared &inv, const Cluster &c, Stats &stats) {
    Basis basis(p.model, cluster_sites(inv, c), p.limits.max_states);
    stats.states = basis.size;
    if (auto path = xx_path(p, inv, c, basis, stats))
        return std::move(*path);
    Z a = 1;
    auto rows = operators(p, inv, c, basis, a, stats);
    auto moments = trace(p, rows, stats);
    Weight z(p.order, p.field_order), out(p.order, p.field_order);
    Z denominator = basis.size;
    for (size_t k = 0; k <= p.order; ++k) {
        if (k)
            denominator *= a * k;
        for (size_t j = 0; j < moments.size(); ++j) {
            stats.integer_bits = std::max(stats.integer_bits, bits(moments[j][k]));
            z.c[j][k] = ratio(moments[j][k], denominator);
        }
    }
    if (p.field_order > 2) {
        out.c = formal::field_log(std::move(z.c));
        return out;
    }
    out.c[0] = formal::unit_log(z.c[0]);
    if (p.source) {
        auto invz = formal::reciprocal(z.c[0]);
        out.c[1] = formal::product(z.c[1], invz);
        out.c[2] = formal::product(z.c[2], invz);
        auto square = formal::product(out.c[1], out.c[1]);
        for (size_t k = 0; k <= p.order; ++k)
            out.c[2][k] -= square[k] / 2;
    }
    return out;
}
} // namespace glc::exact
