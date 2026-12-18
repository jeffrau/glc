#include "glc/pade.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace glc {
namespace {
void validate(const PoleOptions &o) {
    if (o.residue_sign < -1 || o.residue_sign > 1)
        throw std::invalid_argument("residue_sign must be -1, 0 or +1");
    if (o.interval && (!std::isfinite(o.interval->first) || !std::isfinite(o.interval->second) ||
                       o.interval->first > o.interval->second))
        throw std::invalid_argument("interval must have finite ordered endpoints");
    for (auto scale : {o.x_scale, o.f_scale})
        if (scale && (!std::isfinite(*scale) || *scale <= 0))
            throw std::invalid_argument("x_scale and f_scale must be finite and positive");
    for (double t : {o.real_tolerance, o.cancellation_tolerance, o.residue_tolerance})
        if (!std::isfinite(t) || t < 0)
            throw std::invalid_argument("pole tolerances must be finite and nonnegative");
    if (o.real_tolerance >= 1)
        throw std::invalid_argument("real_tolerance must be less than 1");
}

double scale_x(PoleValue p, const PoleOptions &o) {
    return std::max(std::abs(p), o.x_scale.value_or(0));
}

int half_plane(PoleValue p, const PoleOptions &o) {
    if (std::abs(p.imag()) <= o.real_tolerance * scale_x(p, o))
        return 0;
    return p.imag() > 0 ? 1 : -1;
}

// The derivative test measures root conditioning, separately from the
// reciprocal condition of the linear system used to obtain Q.
void simple_residue(const Pade &fit, PadePole &p, const PoleOptions &o) {
    const std::complex<Real> z = p.position;
    std::complex<Real> q{}, dq{}, numerator{};
    Real norm = 0;
    for (auto i = fit.denominator.rbegin(); i != fit.denominator.rend(); ++i) {
        dq = dq * z + q;
        q = q * z + *i;
        norm = norm * std::abs(z) + std::abs(*i);
    }
    const Real slope = std::abs(z * dq);
    if (!std::isfinite(norm) || !std::isfinite(slope) || slope == 0 || norm == 0)
        return;
    if (double condition = double(norm / slope); std::isfinite(condition))
        p.condition = condition;
    if (!(std::abs(q) <= 1e-9L * norm) ||
        slope <= 8 * std::sqrt(std::numeric_limits<double>::epsilon()) * norm)
        return;
    for (auto i = fit.numerator.rbegin(); i != fit.numerator.rend(); ++i)
        numerator = numerator * z + *i;
    const auto residue = numerator / dq;
    const PoleValue r(residue);
    if (!std::isfinite(std::abs(r)) || (r == PoleValue{} && residue != std::complex<Real>{}))
        return;
    p.residue = r;

    // Compare the pole's contribution at the origin to the leading series
    // term on this length scale. For Dlog the residue is dimensionless.
    Real size = std::abs(residue);
    if (o.f_scale || !fit.is_dlog) {
        const Real x = scale_x(p.position, o);
        Real f = o.f_scale.value_or(0);
        if (!o.f_scale) {
            auto first = std::find_if(fit.numerator.begin(), fit.numerator.end(),
                                      [](Real a) { return a != 0; });
            if (first == fit.numerator.end())
                return;
            f = std::abs(*first) * std::pow(x, first - fit.numerator.begin());
        }
        if (!std::isfinite(f) || f == 0)
            return;
        size = size / x / f;
    }
    if (std::isfinite(double(size))) {
        p.scaled_residue = double(size);
        if (size <= o.residue_tolerance)
            p.flags.push_back("small_residue");
    }
}

void screen(PadePole &p, const PoleOptions &o) {
    if (!p.residue) {
        p.defective = true;
        p.flags.push_back("unresolved");
        p.reasons.push_back("unresolved");
    }
    if (p.relative_separation && *p.relative_separation <= o.cancellation_tolerance) {
        p.defective = true;
        p.flags.push_back("near_cancellation");
        if (o.exclude_defective)
            p.reasons.push_back("near_cancellation");
    }
    if ((o.positive || o.interval || o.residue_sign) && half_plane(p.position, o)) {
        p.reasons.push_back("nonreal");
        return;
    }
    if (o.positive && p.position.real() <= 0)
        p.reasons.push_back("nonpositive");
    if (o.interval &&
        (p.position.real() < o.interval->first || p.position.real() > o.interval->second))
        p.reasons.push_back("outside_interval");
    if (o.residue_sign && p.residue &&
        (std::abs(p.residue->imag()) > o.real_tolerance * std::abs(*p.residue) ||
         o.residue_sign * p.residue->real() <= 0))
        p.reasons.push_back("residue_sign");
}

// Assign a fit's poles together. Only one pole from any [m/n] can support
// a branch. Require agreement with every member to prevent chained matches.
void match_fit(std::vector<PoleBranch> &branches, const std::vector<PadePole> &poles,
               const PadeAnalysisOptions &o) {
    std::vector<std::tuple<double, size_t, size_t>> matches;
    for (size_t i = 0; i < poles.size(); ++i) {
        auto p = poles[i].position;
        for (size_t j = 0; j < branches.size(); ++j) {
            const auto &members = branches[j].members;
            if (half_plane(p, o) != half_plane(members.front().position, o))
                continue;
            double distance = 0;
            for (const auto &member : members) {
                auto q = member.position;
                distance =
                    std::max(distance, std::abs(p - q) / std::max(scale_x(p, o), std::abs(q)));
                if (distance > o.match_tolerance)
                    break;
            }
            if (distance <= o.match_tolerance)
                matches.emplace_back(distance, i, j);
        }
    }
    std::sort(matches.begin(), matches.end());
    std::vector<bool> assigned(poles.size()), taken(branches.size());
    for (auto [distance, i, j] : matches)
        if (!assigned[i] && !taken[j]) {
            branches[j].members.push_back(poles[i]);
            assigned[i] = taken[j] = true;
        }
    for (size_t i = 0; i < poles.size(); ++i)
        if (!assigned[i])
            branches.emplace_back().members.push_back(poles[i]);
}

struct Samples {
    std::vector<double> re, im;
    void add(PoleValue z) {
        re.push_back(z.real());
        im.push_back(z.imag());
    }
    static double median(std::vector<double> &values) {
        std::sort(values.begin(), values.end());
        const auto n = values.size();
        return values[(n - 1) / 2] / 2 + values[n / 2] / 2;
    }
    PoleValue center() {
        return {median(re), median(im)};
    }
};

void summarize(PadeAnalysis &result, int highest_fit, const PadeAnalysisOptions &o) {
    auto &consensus = result.consensus;
    const PoleBranch *unique = nullptr;
    int stable = 0;
    for (auto &b : result.branches) {
        std::map<int, std::pair<Samples, Samples>> orders;
        Samples positions, residues;
        for (const auto &p : b.members) {
            positions.add(p.position);
            residues.add(*p.residue);
            orders[p.order].first.add(p.position);
            orders[p.order].second.add(*p.residue);
            for (const auto &q : b.members) {
                b.spread = std::max(b.spread, std::abs(p.position - q.position));
                b.residue_spread = std::max(b.residue_spread, std::abs(*p.residue - *q.residue));
            }
        }
        b.position = positions.center();
        b.residue = residues.center();
        for (auto &[order, values] : orders)
            b.by_order.push_back({order, int(values.first.re.size()), values.first.center(),
                                  values.second.center()});
        b.stable = int(b.members.size()) >= o.min_fits && int(orders.size()) >= o.min_orders &&
                   orders.rbegin()->first == highest_fit;
        if (b.stable) {
            ++stable;
            unique = &b;
        }
    }
    if (stable == 1) {
        consensus = {"stable",        unique->position,       unique->residue,
                     unique->spread,  unique->residue_spread, int(unique->members.size()),
                     unique->by_order};
    } else {
        consensus.status = stable                    ? "ambiguous"
                           : result.branches.empty() ? "no_candidate"
                                                     : "insufficient";
    }
}
} // namespace

std::vector<PadePole> Pade::pole_diagnostics(const PoleOptions &o) const {
    validate(o);
    std::vector<PadePole> result;
    for (size_t i = 0; i < poles.size(); ++i) {
        auto &p = result.emplace_back();
        p.m = int(numerator.size()) - 1;
        p.n = int(denominator.size()) - 1;
        p.order = p.m + p.n + (is_dlog ? origin_power + 1 : 0);
        p.position = poles[i];
        if (reciprocal_condition <= 1e-12L)
            p.flags.push_back("ill_conditioned_fit");
        for (auto z : zeros) {
            double distance = std::abs(p.position - z);
            if (!p.zero_distance || distance < *p.zero_distance) {
                p.zero_distance = distance;
                p.nearest_zero = z;
                double scale = std::max(std::abs(p.position) + std::abs(z), o.x_scale.value_or(0));
                if (scale > 0)
                    p.relative_separation = distance / scale;
            }
        }
        for (size_t j = 0; j < poles.size(); ++j)
            if (i != j) {
                double distance = std::abs(p.position - poles[j]);
                if (!p.nearest_pole_distance || distance < *p.nearest_pole_distance)
                    p.nearest_pole_distance = distance;
            }
        simple_residue(*this, p, o);
        screen(p, o);
    }
    return result;
}

PoleSelection Pade::select_pole(const PoleOptions &o) const {
    PoleSelection result;
    for (auto &p : pole_diagnostics(o))
        (p.reasons.empty() ? result.candidates : result.rejected).push_back(std::move(p));
    if (result.candidates.size() == 1) {
        result.status = "selected";
        result.position = result.candidates[0].position;
        result.residue = result.candidates[0].residue;
    } else {
        result.status = result.candidates.empty() ? "no_candidate" : "ambiguous";
    }
    return result;
}

PadeAnalysis pade_analysis(const Series &s, const PadeAnalysisOptions &o) {
    validate(o);
    if (o.max_degree < 1 || o.max_degree > 64 || o.min_order < 0 || o.min_fits < 1 ||
        o.min_orders < 1 || !std::isfinite(o.match_tolerance) || o.match_tolerance < 0 ||
        o.match_tolerance >= 1)
        throw std::invalid_argument(
            "require max_degree in 1..64, min_order >= 0, positive min_fits "
            "and min_orders, and match_tolerance in [0,1)");
    if (s.c.empty() ||
        !std::all_of(s.c.begin(), s.c.end(), [](Real c) { return std::isfinite(c); }))
        throw std::invalid_argument("expected finite series coefficients");
    int loss = 0;
    Series logarithmic;
    if (o.dlog) {
        auto first = std::find_if(s.c.begin(), s.c.end(), [](Real c) { return c != 0; });
        if (first == s.c.end())
            throw std::invalid_argument("Dlog of a zero series is undefined");
        loss = int(first - s.c.begin()) + 1;
        // Only the prefix needed by the largest fit enters the derivative.
        // The origin term is analytic bookkeeping, never an additional vote.
        if (s.order() > size_t(loss)) {
            Series reduced;
            auto count = std::min<size_t>(s.c.end() - first, 2 * o.max_degree + 2);
            reduced.c.assign(first, first + count);
            logarithmic = reduced.derivative() / reduced;
        }
    }
    PadeAnalysis result;
    int highest_fit = -1;
    // Start branches at high order. Each degree pair has exactly one
    // independent input prefix, including when more coefficients are known.
    for (int total = 2 * o.max_degree; total > 0; --total) {
        int order = total + loss;
        if (order < o.min_order || size_t(order) > s.order())
            continue;
        for (int n = 1; n <= o.max_degree; ++n) {
            int m = total - n;
            if (m < 0 || m > o.max_degree || std::abs(m - n) > 2)
                continue;
            PadeRow row{m, n, order, {}, {}};
            try {
                row.fit = pade(o.dlog ? logarithmic : s, m, n);
                if (o.dlog) {
                    row.fit->is_dlog = true;
                    row.fit->origin_power = loss - 1;
                }
            } catch (const std::runtime_error &e) {
                row.reason = e.what();
            }
            if (row.fit) {
                highest_fit = std::max(highest_fit, order);
                std::vector<PadePole> candidates;
                for (auto &p : row.fit->pole_diagnostics(o)) {
                    result.poles.push_back(p);
                    (p.reasons.empty() ? candidates : result.rejected).push_back(std::move(p));
                }
                match_fit(result.branches, candidates, o);
            }
            result.approximants.push_back(std::move(row));
        }
    }
    summarize(result, highest_fit, o);
    return result;
}
} // namespace glc
