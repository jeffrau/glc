#include "exact_dyadic.hpp"
#include "nlce_space.hpp"

namespace glc::experimental::nlce_detail {
namespace {
struct Sum {
    Real value = 0, error = 0;
    void add(Real x) {
        detail::add_compensated(value, error, x);
    }
    Real total() const {
        return value + error;
    }
};

// One joint charge eigenspace (possibly many disconnected components).
// The conditional distributions within these groups do not depend on the shift.
struct Group {
    Size first, end;
    int state;
    Real low, z = 0, mean = 0, heat = 0, gap = 0, weight = 0;
};

void reduce(Group &g, const std::vector<int> &levels, const Real *energy, Real beta) {
    // Always retain a group's own ground state. A globally tiny group at
    // the unshifted field can become dominant anywhere else on the grid.
    Sum z, numerator;
    for (Size i = g.first; i < g.end; ++i) {
        Real x = energy[levels[i]] - g.low;
        Real p = std::exp(-beta * x);
        z.add(p);
        numerator.add(p * x);
    }
    g.z = z.total();
    g.mean = numerator.total() / g.z;
    Sum heat;
    for (Size i = g.first; i < g.end; ++i) {
        Real x = energy[levels[i]] - g.low;
        Real p = std::exp(-beta * x);
        if (p) {
            Real dx = beta * (x - g.mean);
            heat.add(p * dx * dx);
        }
    }
    g.heat = heat.total() / g.z;
}
} // namespace

Size charge_workspace(Size d, Size n) {
    // One signature at a time. In the worst case every level is distinct.
    const Size level = plus(sizeof(Group) + sizeof(int) + 1, product(n, sizeof(Real)));
    return plus(product(d, level), product(n, sizeof(Sum) + sizeof(Real)));
}

Values charge_trace(const Space &s, const Real *energy, const std::vector<int> &origin,
                    const Measurement &m, const NLCERequest &r) {
    const auto &grid = *r.charge_sweep;
    const Size n = r.means.size();
    check(origin.size() == Size(s.d), "incomplete charge labels");
    // origin is the transported product-state label, including for each
    // symmetry copy. Never transfer the root's charges to its copies.
    std::vector<Real> charges(product(n, origin.size()));
    auto q = [&](int x, Size a) -> Real & { return charges[x * n + a]; };
    std::vector<bool> seen(s.d);
    for (int x : origin) {
        if (seen[x])
            continue;
        seen[x] = true;
        for (Size a = 0; a < n; ++a) {
            detail::ExactDyadic total;
            for (const auto &v : m.ops)
                if (Size(v.channel) == a && !v.op->zero)
                    s.column(v, x, [&](int, Complex z) { total += detail::ExactDyadic(z.real()); });
            q(x, a) = total.rounded();
            check(std::isfinite(q(x, a)), "nonfinite charge label");
        }
    }
    std::vector<int> levels(s.d);
    std::iota(levels.begin(), levels.end(), 0);
    auto less = [&](int i, int j) {
        for (Size a = 0; a < n; ++a) {
            Real x = q(origin[i], a), y = q(origin[j], a);
            if (x != y)
                return x < y;
        }
        return false;
    };
    std::sort(levels.begin(), levels.end(), less);
    std::vector<Group> groups;
    groups.reserve(s.d);
    for (Size i = 0; i < levels.size();) {
        Real low = energy[levels[i]];
        Size j = i + 1;
        while (j < levels.size() && !less(levels[i], levels[j])) {
            low = std::min(low, energy[levels[j]]);
            ++j;
        }
        groups.push_back({i, j, origin[levels[i]], low});
        i = j;
    }

    Values raw;
    std::vector<Sum> means(n);
    std::vector<Real> center(n);
    for (Size b = 0; b < r.betas.size(); ++b) {
        Real beta = r.betas[b];
        for (auto &g : groups)
            reduce(g, levels, energy, beta);
        for (Size k = 0; k < grid.shifts.size(); ++k) {
            const Real shift = grid.shifts[k];
            auto gap = [&](const Group &a, const Group &b) {
                return std::fma(-shift, q(a.state, grid.source) - q(b.state, grid.source),
                                a.low - b.low);
            };
            const Group *base = &groups.front();
            for (auto &g : groups)
                if (gap(g, *base) < 0)
                    base = &g;
            const Real e0 = std::fma(-shift, q(base->state, grid.source), base->low);
            Sum norm, de;
            std::fill(means.begin(), means.end(), Sum{});
            for (auto &g : groups) {
                g.gap = gap(g, *base);
                g.weight = g.z * std::exp(-beta * g.gap);
                norm.add(g.weight);
                de.add(g.weight * (g.gap + g.mean));
                for (Size a = 0; a < n; ++a)
                    means[a].add(g.weight * (q(g.state, a) - q(base->state, a)));
            }
            const Real z = norm.total(), u = de.total() / z;
            auto store = [&](Channel key, Real value) {
                auto &row = raw[key];
                if (row.empty())
                    row.resize(r.points());
                row[k * r.betas.size() + b] = value;
            };
            store({Quantity::log_partition}, std::log(z) - beta * e0);
            store({Quantity::energy}, e0 + u);
            store({Quantity::entropy}, std::log(z) + beta * u);
            // Law of total variance for the shifted energy.
            Sum heat;
            for (const auto &g : groups)
                if (g.weight) {
                    Real dx = beta * (g.gap + g.mean - u);
                    heat.add(g.weight * g.heat + g.weight * dx * dx);
                }
            store({Quantity::heat_capacity}, heat.total() / z);
            for (Size a = 0; a < n; ++a) {
                center[a] = means[a].total() / z;
                store({Quantity::mean, int(a)}, q(base->state, a) + center[a]);
            }
            auto response = [&](Size i, Size j) {
                Sum covariance;
                for (const auto &g : groups) {
                    auto delta = [&](Size a) {
                        return (q(g.state, a) - q(base->state, a)) - center[a];
                    };
                    covariance.add(g.weight * delta(i) * delta(j));
                }
                store({Quantity::susceptibility, int(i), int(j)}, beta * (covariance.total() / z));
            };
            if (r.susceptibilities) {
                for (auto [i, j] : *r.susceptibilities)
                    response(i, j);
            } else
                for (Size i = 0; i < n; ++i)
                    for (Size j = i; j < n; ++j)
                        response(i, j);
        }
    }
    return raw;
}
} // namespace glc::experimental::nlce_detail
