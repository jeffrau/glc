#include "nlce_sums.hpp"

namespace glc::experimental::nlce_detail {
namespace {
constexpr Size terms = 24;
constexpr Size max_bins = 8193;
constexpr Size entry = 2 * sizeof(Complex);
constexpr Size restart = 32;
// On a platform with binary64 trace arithmetic allow less amplification.
constexpr Real split_threshold = std::numeric_limits<Real>::digits > 53 ? .125L : .5L;
Size band_limit(const NLCERequest &r) {
    return std::clamp<Size>(r.betas.size(), 1, max_bands);
}

bool try_levels(const NLCERequest &r) {
    return r.kubo_sum == kubo_summation::regrouped ||
           (r.kubo_sum == kubo_summation::automatic && r.betas.size() >= 8);
}
bool try_moments(const NLCERequest &r) {
    return r.time_sum == time_summation::moments ||
           (r.time_sum == time_summation::automatic && r.times.size() >= 32);
}
Size bin_limit(const NLCERequest &r, Size d) {
    return r.time_sum == time_summation::moments ? max_bins
                                                 : std::min(max_bins, product(d, d) / 16);
}
} // namespace

// The spectrum is unknown at planning time. Cap the optional storage, then
// choose using the observed width. An automatic choice cannot evict the
// direct calculation, even when only a single column fits in the budget.
Size reserve_sums(Job &job, const NLCERequest &r, Size used) {
    const Size limit = r.limits.max_dense_workspace_bytes;
    if (used >= limit)
        return used;
    Size need = 0;
    if (try_levels(r) && response_count(r))
        need = plus(product(product(job.h.size, response_count(r)), entry * band_limit(r)),
                    product(r.betas.size(), sizeof(Size)));
    if (try_moments(r) && !r.time_pairs.empty()) {
        Size bytes = product(product(r.time_pairs.size(), terms * entry), bin_limit(r, job.h.size));
        if (r.time_sum == time_summation::automatic)
            bytes = std::min<Size>(bytes, 16 << 20);
        need = plus(need, bytes);
    }
    job.sum_workspace = std::min(need, limit - used);
    return used + job.sum_workspace;
}

spectral_sums::spectral_sums(Job &j, const NLCERequest &r, const Energies &e,
                             const std::vector<Ensemble> &t, Size nt, Size nk)
    : job(j), times(r.times), thermal(t) {
    if (!nt && !nk)
        return;
    const Real span = e.maxCoeff() - e.minCoeff();
    Size available = job.sum_workspace;
    if (nk && try_levels(r))
        choose_kubo(r, span, nk, available);
    (bands ? job.kubo_regrouped_sums : job.kubo_direct_sums) += nk;
    if (nt)
        choose_time(r, span, nt, available);
}

void spectral_sums::choose_kubo(const NLCERequest &r, Real span, Size pairs, Size &available) {
    const Size per = product(product(job.h.size, pairs), entry);
    const Size indices = product(thermal.size(), sizeof(Size));
    if (std::none_of(thermal.begin(), thermal.end(),
                     [&](auto &p) { return p.beta * span >= split_threshold; }))
        return;
    if (plus(per, indices) > available) {
        check(r.kubo_sum == kubo_summation::automatic,
              "nlce_kubo_sum regrouped exceeds max_local_workspace_bytes");
        return;
    }
    cold_first.reserve(thermal.size());
    for (Size k = 0; k < thermal.size(); ++k)
        if (thermal[k].beta > 0)
            cold_first.push_back(k);
    std::sort(cold_first.begin(), cold_first.end(),
              [&](Size a, Size b) { return thermal[a].beta > thermal[b].beta; });
    // A single hot point must not limit the whole sweep. Each band spans
    // at most a factor of two in beta. Leave any excess hot tail direct.
    Size capacity = std::min(band_limit(r), (available - indices) / per);
    for (Size i = 0; i < cold_first.size() && bands < capacity;) {
        Real beta = thermal[cold_first[i]].beta;
        if (beta * span < split_threshold)
            break;
        ++i;
        while (i < cold_first.size() && thermal[cold_first[i]].beta >= beta / 2 &&
               thermal[cold_first[i]].beta * span >= split_threshold)
            ++i;
        ends[bands++] = i;
    }
    levels = trace_sum(pairs * job.h.size * bands);
    available -= indices + bands * per;
}

void spectral_sums::add_kubo(Size pair, int i, int j, Real gap, Complex xy, trace_sum &out) {
    const Real width = std::abs(gap);
    auto direct = [&](Size k) {
        const auto &t = thermal[k];
        const auto &p = t.weights;
        Real f = width == 0 ? t.beta * p[i]
                            : std::max(p[i], p[j]) * (-std::expm1(-t.beta * width) / width);
        out.add(k, f * xy);
    };
    // W_ji (p_i-p_j)/(E_j-E_i). Accumulate each ordered transition
    // once, without assuming W_ij=W_ji, also for cross-sector operators.
    // The ratio (p_i+p_j)/|p_i-p_j| is coth(beta*width/2). Keep it
    // below 17 at every regrouped temperature, including near crossings.
    Size eligible = 0;
    while (eligible < bands &&
           thermal[cold_first[ends[eligible] - 1]].beta * width >= split_threshold)
        ++eligible;
    if (eligible) {
        const Complex z = xy / gap;
        if (std::isfinite(z.real()) && std::isfinite(z.imag())) {
            // Deposit in the hottest safe band only. A suffix sum below
            // includes the same coefficient at every colder temperature.
            Size base = (pair * bands + eligible - 1) * job.h.size;
            levels.add(base + i, z);
            levels.add(base + j, -z);
            for (Size k = ends[eligible - 1]; k < cold_first.size(); ++k)
                direct(cold_first[k]);
            ++job.kubo_regrouped_terms;
            return;
        }
    }
    ++job.kubo_direct_terms;
    for (Size k = 0; k < thermal.size(); ++k)
        direct(k);
}

void spectral_sums::finish_kubo(Size pair, trace_sum &out) {
    const Size d = job.h.size;
    for (Size b = bands; b > 0; --b) {
        const Size base = (pair * bands + b - 1) * d;
        if (b < bands)
            for (Size i = base; i < base + d; ++i) {
                levels.add(i, levels.value[i + d]);
                levels.add(i, levels.correction[i + d]);
            }
        for (Size j = b == 1 ? 0 : ends[b - 2]; j < ends[b - 1]; ++j) {
            Size k = cold_first[j];
            for (Size i = 0; i < d; ++i)
                out.add(k, thermal[k].weights[i] *
                               (levels.value[base + i] + levels.correction[base + i]));
        }
    }
}

void spectral_sums::choose_time(const NLCERequest &r, Real span, Size pairs, Size available) {
    const bool automatic = r.time_sum == time_summation::automatic;
    if (r.time_sum == time_summation::direct || (automatic && times.size() < 8)) {
        job.time_direct_sums += pairs;
        return;
    }
    for (Real t : times)
        duration = std::max(duration, std::abs(t));
    const Real extent = span * duration;
    const bool bounded = std::isfinite(extent) && extent <= max_bins - 1;
    if (bounded && try_moments(r)) {
        half = Size(std::floor(.5L * extent + .5L));
        const Size bins = half * 2 + 1;
        stride = bins * terms;
        const Size count = product(stride, pairs);
        if (bins <= bin_limit(r, job.h.size) && count <= available / entry) {
            moments = trace_sum(count);
            method = time_summation::moments;
            job.time_moment_sums += pairs;
            return;
        }
        check(automatic, "nlce_time_sum moments exceeds max_local_workspace_bytes");
    }
    check(r.time_sum != time_summation::moments,
          "nlce_time_sum moments needs too many energy intervals");
    // A regular grid rounded to binary64 can have different consecutive
    // differences. Correct the phase at each supplied time rather than
    // replacing the grid by a nearby one. Restart frequently to limit drift.
    if (bounded && times.size() >= 2) {
        step = (times.back() - times.front()) / (times.size() - 1);
        bool regular = std::isfinite(step);
        for (Size k = 1; regular && k < times.size(); ++k) {
            const Real residual = (times[k] - times[k - k % restart]) - (k % restart) * step;
            regular = std::abs(residual) * span <= 1e-11L;
        }
        if (regular) {
            method = time_summation::recurrence;
            job.time_recurrence_sums += pairs;
            return;
        }
    }
    check(automatic, "nlce_time_sum recurrence requires a regular grid with bounded phases");
    job.time_direct_sums += pairs;
}

void spectral_sums::advance(Real gap, Complex weight, trace_sum &out) const {
    const Complex ratio = std::polar(Real(1), gap * step);
    Complex phase;
    for (Size k = 0; k < times.size(); ++k) {
        const Size offset = k % restart;
        if (!offset)
            phase = weight * std::polar(Real(1), gap * times[k]);
        else
            phase *= ratio;
        const Real delta = gap * ((times[k] - times[k - offset]) - offset * step);
        // |delta| <= 1e-11, hence the missing quadratic term is <= 5e-23.
        out.add(k, times[k] == 0 ? weight : phase + Complex(-phase.imag(), phase.real()) * delta);
    }
}

void spectral_sums::add_time(Size pair, Real gap, Complex weight, trace_sum &out) {
    if (method == time_summation::moments) {
        // Store centred moments of the signed phase at the largest |t|.
        // Adjacent centres differ by two, so |x| <= 1 for every transition.
        const Real phase = gap * duration;
        const int bin = int(std::round(phase * .5L));
        const Real x = phase - 2 * bin;
        const Size base = pair * stride + Size(int(half) + bin) * terms;
        moments.add(base, weight);
        if (x != 0)
            for (Size k = 1; k < terms; ++k) {
                weight *= x;
                moments.add(base + k, weight);
            }
    } else if (method == time_summation::recurrence) {
        advance(gap, weight, out);
    } else {
        for (Size k = 0; k < times.size(); ++k) {
            const Real phase = gap * times[k];
            if (!std::isfinite(phase))
                throw std::overflow_error("NLCE: nonfinite correlation phase");
            out.add(k, phase == 0 ? weight : weight * std::polar(Real(1), phase));
        }
    }
}

void spectral_sums::finish_time(Size pair, trace_sum &out) {
    if (method != time_summation::moments)
        return;
    // Taylor's integral remainder on the imaginary axis is bounded by
    // |x*t/duration|^24 / 24! per unit absolute weight. This is an absolute
    // bound before floating-point rounding and linked subtraction.
    for (Size bin = 0; bin <= 2 * half; ++bin) {
        const Size base = pair * stride + bin * terms;
        Complex coefficients[terms];
        Real factorial = 1;
        int last = -1;
        for (Size k = 0; k < terms; ++k) {
            if (k)
                factorial *= k;
            coefficients[k] = (moments.value[base + k] + moments.correction[base + k]) / factorial;
            if (coefficients[k] != Complex{})
                last = int(k);
        }
        if (last < 0)
            continue;
        const Real center = 2 * (int(bin) - int(half));
        for (Size k = 0; k < times.size(); ++k) {
            const Real u = duration ? times[k] / duration : 0;
            Complex z = coefficients[last];
            for (int j = last; j > 0; --j)
                z = coefficients[j - 1] + u * Complex(-z.imag(), z.real());
            out.add(k, center == 0 || u == 0 ? z : std::polar(Real(1), center * u) * z);
        }
    }
}
} // namespace glc::experimental::nlce_detail
