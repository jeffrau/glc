#include "abstract_json.hpp"
#include <set>
#include "moment_json.hpp"
#include "static_json.hpp"
#include "thermal_fisher.hpp"
#include <numeric>

namespace glc {
void combine_graph_work(abstract_ht::Summary &r, const abstract_ht::Summary &b) {
    if (r.uniform[0] != b.uniform[0])
        throw std::logic_error("abstract spin rotations disagree on the partition function");
    r.cache_bytes = std::max(r.cache_bytes, b.cache_bytes);
    r.traces += b.traces;
    r.words += b.words;
    r.hits += b.hits;
    r.children += b.children;
    r.workspace = std::max(r.workspace, b.workspace);
    r.states = std::max(r.states, b.states);
    for (auto &[phase, time] : b.seconds)
        r.seconds[phase] += time;
}

void graph_stats(Json &out, const abstract_ht::Summary &r) {
    std::vector<std::string> embeddings;
    for (auto &n : r.embeddings)
        embeddings.push_back(n.str());
    out["backend"] = "high_temperature";
    out["algorithm"] = "abstract_graphs";
    out["kernel"] = "integer_marked_graph";
    out["cluster_kind"] = "embeddable abstract interaction graphs";
    out["cluster_count"] = r.fits;
    out["worker_threads"] = r.threads;
    out["phase_seconds"] = r.seconds;
    out["kernel_cache"] = {{"hits", r.hits}, {"estimated_bytes", r.cache_bytes}};
    out["finite_traces"] = r.traces + r.words;
    out["abstract_graphs"] = {{"generated", r.graphs},
                              {"active", r.active},
                              {"embeddable", r.fits},
                              {"sector_traces", r.traces},
                              {"connected_word_traces", r.words},
                              {"subtractions", r.children},
                              {"largest_product_dimension", r.states},
                              {"largest_workspace_bytes", r.workspace},
                              {"bipartite", r.bipartite},
                              {"generated_by_edges", r.levels},
                              {"solved_by_edges", r.solved},
                              {"embeddings_by_edges", embeddings}};
}

namespace {
struct Magnetic {
    std::string name;
    std::vector<Vec3> axes;
    bool uniform() const {
        return std::all_of(axes.begin(), axes.end(),
                           [&](const Vec3 &v) { return v == axes.front(); });
    }
};

// Decimal input such as 1 and 0.1 has no small common unit in binary. Read each
// value as the simplest fraction which rounds to the very same double. Rounding
// is a function, so different doubles never share a fraction. Reject the rest.
Real read_ratios(const Model &m, std::map<Real, std::int64_t> &out) {
    constexpr std::int64_t bound = 1000000;
    auto refuse = [] {
        throw std::invalid_argument(
            "abstract_graphs requires exchange ratios with small integers. Rescale the exchanges "
            "to integers and beta accordingly, or omit the algorithm");
    };
    std::map<Real, std::pair<std::int64_t, std::int64_t>> value;
    std::int64_t den = 1;
    for (auto &b : m.bonds)
        for (int i = 0; i < 3; ++i) {
            const Real x = b.exchange(i, i);
            if (value.contains(x))
                continue;
            // Continued fraction. A fraction this small is always a convergent.
            std::int64_t p0 = 0, q0 = 1, p1 = 1, q1 = 0;
            if (!std::isfinite(double(x)) || (x != 0 && double(x) == 0))
                refuse();
            Real rest = std::abs(double(x));
            for (;;) {
                if (rest > bound)
                    refuse();
                const auto a = std::int64_t(std::floor(rest));
                if (a > (std::int64_t(1) << 40) / std::max(p1, q1))
                    refuse();
                const auto p2 = a * p1 + p0, q2 = a * q1 + q0;
                p0 = p1, q0 = q1, p1 = p2, q1 = q2;
                if (q1 > bound)
                    refuse();
                if (double(p1) / double(q1) == std::abs(double(x)))
                    break;
                if (rest == a)
                    refuse();
                rest = 1 / (rest - a);
            }
            value[x] = {x < 0 ? -p1 : p1, q1};
            den = std::lcm(den, q1);
            if (den > (std::int64_t(1) << 40))
                refuse();
        }
    std::int64_t common = 0;
    for (auto &[x, v] : value) {
        if (std::abs(v.first) > (std::int64_t(1) << 62) / den)
            refuse();
        common = std::gcd(common, v.first * (den / v.second));
    }
    if (!common)
        refuse();
    std::map<std::int64_t, Real> seen;
    for (auto &[x, v] : value) {
        auto c = v.first * (den / v.second) / common;
        if (std::abs(c) > bound || !seen.try_emplace(c, x).second)
            refuse();
        out[x] = c;
    }
    return Real(common) / den;
}

Real integer_units(const Model &m, abstract_ht::Request &p) {
    if (!m.field.isZero(0))
        throw std::invalid_argument("abstract_graphs requires zero field");
    for (auto &a : m.atoms)
        if ((a.field && !a.field->isZero(0)) || (a.onsite.size() && !a.onsite.isZero(0)))
            throw std::invalid_argument(
                "abstract_graphs does not support site fields or onsite terms");
    Real unit = 0;
    for (auto &b : m.bonds)
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                if (j != i && b.exchange(i, j) != 0)
                    throw std::invalid_argument(
                        "abstract_graphs requires diagonal exchange in common spin axes");
            // Exact GCD of the supplied binary values. Do not merge close colours.
            for (Real x = std::abs(b.exchange(i, i)); x != 0;) {
                Real r = std::fmod(unit, x);
                unit = x;
                x = r;
            }
        }
    if (!unit)
        unit = 1;
    auto small = [](Real q) { return std::abs(q) <= 1000000 && std::round(q) == q; };
    bool exact = true;
    for (auto &b : m.bonds)
        for (int i = 0; i < 3; ++i) {
            Real q = b.exchange(i, i) / unit;
            exact &= small(q) && q * unit == b.exchange(i, i);
        }
    std::map<Real, std::int64_t> ratios;
    if (!exact)
        unit = read_ratios(m, ratios);
    bool double_unit = false;
    for (auto &b : m.bonds) {
        auto &c = p.exchange.emplace_back();
        for (int i = 0; i < 3; ++i) {
            c[i] = int(exact ? b.exchange(i, i) / unit : Real(ratios.at(b.exchange(i, i))));
            double_unit |= (c[i] - c[0]) % 2 != 0;
        }
    }
    if (m.atoms.front().twice_spin == 2 && double_unit) {
        for (auto &c : p.exchange)
            for (auto &x : c)
                x *= 2;
        unit /= 2;
    }
    return unit;
}
const json &structure_probes(const json &input) {
    const auto &spec = input.at("static_structure");
    if (!spec.is_object() || !spec.contains("probes") || !spec.at("probes").is_array() ||
        spec.at("probes").empty())
        throw std::invalid_argument("abstract_graphs static_structure requires probes");
    return spec.at("probes");
}

bool magnetic_probe(const json &q) {
    const auto kind = q.value("kind", "spin");
    return kind == "spin" || kind == "moment";
}

Magnetic magnetic_source(const Model &m, const json &q) {
    if (!magnetic_probe(q))
        throw std::invalid_argument(
            "Integer abstract_graphs supports spin and moment probes only. "
            "Try limits={\"thermal_graph_kernel\": \"general\"} for this measurement.");
    const int sites = int(m.atoms.size());
    const auto kind = q.value("kind", "spin");
    auto s = parse_spin_probe(q, sites);
    Magnetic a{q.value("name", kind), {}};
    for (int i = 0; i < sites; ++i) {
        Vec3 d = s.direction;
        if (kind == "moment")
            d = m.mu_b * m.atoms[i].g.transpose() * d;
        if (!s.weights.empty())
            d *= s.weights[i];
        a.axes.push_back(d);
    }
    return a;
}

bool commutes(const Magnetic &q, const abstract_ht::Request &p) {
    if (!q.uniform())
        return false;
    for (int a = 0; a < 3; ++a)
        if (q.axes.front()[a])
            for (const auto &c : p.exchange)
                if (c[(a + 1) % 3] != c[(a + 2) % 3])
                    return false;
    return true;
}

bool tensor_mean(const json &q, std::size_t idx, const ThermalPairs &selected,
                 const ThermalPairs &spatial) {
    auto references = [&](const ThermalPairs &pairs) {
        return pairs && std::any_of(pairs->begin(), pairs->end(),
                                    [&](auto ij) { return ij.first == idx || ij.second == idx; });
    };
    return q.value("kind", "spin") == "bond" && !q.contains("matrices") && selected &&
           !references(selected) && !references(spatial);
}
} // namespace

// Check the complete request before any graph work. Arithmetic overflow and
// resource errors in a selected solver never change the kernel.
bool integer_thermal_request(const json &input, const Model &m, int n, const Limits *automatic) {
    const int spin = m.atoms.front().twice_spin;
    for (const auto &a : m.atoms)
        if (a.twice_spin != spin || spin > 100)
            return false;
    abstract_ht::Request p;
    try {
        integer_units(m, p);
    } catch (const std::invalid_argument &) {
        return false;
    }
    std::set<abstract_ht::Exchange> colors(p.exchange.begin(), p.exchange.end());
    colors.erase(abstract_ht::Exchange{});
    if (colors.size() > 32)
        return false;
    // No other graph trace supports cumulants. Keep their detailed guards.
    if (input.contains("thermal_cumulants"))
        return !automatic;

    const bool higher = input.at("expansion").value("field_order", 2) > 2;
    if (automatic && higher && (input.contains("spatial_susceptibilities") ||
                                (input.contains("observables") && input.at("observables").size() != 1)))
        return false;
    auto magnetic = [&](const json &q) {
        return magnetic_probe(q) && (!higher || commutes(magnetic_source(m, q), p));
    };
    if (input.contains("observable") && !magnetic(input.at("observable")))
        return false;
    bool equal = input.contains("static_structure");
    if (input.contains("observables")) {
        const auto selected = thermal_pairs(input);
        const auto spatial = thermal_pairs(input, "spatial_susceptibilities");
        std::size_t i = 0;
        for (const auto &q : input.at("observables")) {
            if (tensor_mean(q, i++, selected, spatial))
                equal = true;
            else if (!magnetic(q))
                return false;
        }
    }
    bool supported = true;
    auto check = [&](const json &q) { supported &= magnetic_probe(q); };
    if (input.contains("static_structure"))
        for (const auto &q : structure_probes(input))
            check(q);
    fisher_request(input, check);
    const auto powers = frequency_request(input, n, check);
    equal |= powers.contains(0);
    const int cap = abstract_ht::integer_order_limit(spin);
    const int power = powers.empty() ? 0 : *powers.rbegin();
    if (!supported || n > cap - (equal ? 2 : 0) || n > cap - power)
        return false;
    if (!automatic)
        return true;

    // Colourings are generated before embedding. With many distinct tensor
    // ratios most of them may be unplaceable, even with local repetition.
    const int total = n + power, vertices = total + 1;
    std::size_t colourings = 1;
    for (int i = 0; i < total; ++i) {
        if (colors.empty() || colors.size() > 4096 / colourings)
            return false;
        colourings *= colors.size();
    }

    // Before switching away from interaction clusters, bound all traces
    // without generating a catalogue. A connected graph with t edges has at
    // most t+1 vertices. Charge every pair, every requested power, full depth
    // and the larger of the sector and word workspaces.
    int states = 1;
    for (int i = 0; i < vertices; ++i) {
        if (states > INT_MAX / (spin + 1))
            return false;
        states *= spin + 1;
    }
    if (automatic->max_states && std::size_t(states) > *automatic->max_states)
        return false;
    auto bytes = abstract_ht::sector_bytes(spin, states, total, total, n,
                                            vertices * (vertices + 1) / 2, powers.size(),
                                            input.contains(qfi_key));
    if (std::max(bytes, abstract_ht::word_bytes(spin, n, equal)) >
        automatic->dense_bytes_per_worker())
        return false;

    // Bound the 128-bit partial sums checked by sector_trace for every
    // axis rotation. Per edge the diagonal costs at most |J|max and
    // the two ladder combinations together at most 2|J|max. For higher
    // spins allow four moves of size 2|J|max (2S)^2 plus the diagonal.
    std::int64_t largest = 0;
    for (const auto &edge : p.exchange)
        for (auto j : edge)
            largest = std::max<std::int64_t>(largest, std::abs(j));
    const int mark = spin > 2 ? spin : 1;
    const auto radius = total * largest * (spin > 2 ? 9 * spin * spin : 3);
    const auto factor = std::max<std::int64_t>(radius, vertices * mark);
    abstract_ht::Integer bound = abstract_ht::Integer(states) * mark * mark * (n + 2);
    for (int i = 0; i < total; ++i)
        bound *= factor;
    return (bound << power) < (abstract_ht::Integer(1) << 126);
}

void abstract_json(json &out, const json &input, const Model &m, int n, Limits limits,
                   Progress progress) {
    using namespace abstract_ht;
    const int sites = int(m.atoms.size());
    const int cap = integer_order_limit(m.atoms.front().twice_spin);
    const Units units(m.atoms.front().twice_spin);
    const Real z = units.single;
    auto parse = [&](const json &q) { return magnetic_source(m, q); };
    const bool multi = input.contains("observables");
    const auto selected = thermal_pairs(input);
    // Only translated bilinear means can use the equal-time pair table.
    // Preserve the original channel numbering for mixed requests.
    struct BondMean {
        std::size_t source;
        int edge;
        Vec3 diagonal;
    };
    std::vector<BondMean> bonds;
    auto spatial_pairs = thermal_pairs(input, "spatial_susceptibilities");
    std::vector<Magnetic> sources;
    auto source = [&](const json &q) -> Magnetic {
        if (q.value("kind", "spin") != "bond")
            return parse(q);
        std::size_t idx = sources.size();
        if (!tensor_mean(q, idx, selected, spatial_pairs))
            throw std::invalid_argument(
                "Integer abstract_graphs supports bond tensors only as add_expectation means. "
                "Try limits={\"thermal_graph_kernel\": \"general\"} for this measurement.");
        auto &ids = q.at("bond_indices");
        for (std::size_t j = 0; j < ids.size(); ++j) {
            auto t = tensor(q.contains("tensor") ? q.at("tensor") : q.at("tensors").at(j));
            bonds.push_back({idx, ids[j].get<int>(), t.diagonal()});
        }
        return {q.at("name").get<std::string>(), std::vector<Vec3>(sites, Vec3::Zero())};
    };
    if (multi)
        for (const auto &q : input.at("observables")) {
            auto op = source(q);
            if (std::any_of(sources.begin(), sources.end(),
                            [&](auto &s) { return s.name == op.name; }))
                throw std::invalid_argument("duplicate thermal source name");
            sources.push_back(std::move(op));
        }
    if (input.contains("observable"))
        sources.push_back(parse(input.at("observable")));
    Request p;
    p.order = n;
    p.limits = limits;
    const auto scale = integer_units(m, p) / units.exchange;
    p.equal = input.contains("static_structure");
    p.kubo = input.contains("spatial_susceptibilities");
    const int field = input.at("expansion").value("field_order", 2);
    bool response = !sources.empty() && (!selected || !selected->empty());
    if (field < 2 || (field > 2 && (!response || sources.size() != 1 || p.kubo || !bonds.empty())))
        throw std::invalid_argument("abstract_graphs requires field_order>=2 and a single uniform "
                                    "response for higher derivatives");
    // Independent pi rotations eliminate cross-axis two-point functions.
    // Only equivalent axes may share a trace, and a uniform source commutes
    // with H only when the two perpendicular exchanges agree on every edge.
    auto same = [&](int a, int b) {
        for (auto &c : p.exchange)
            if (c[a] != c[b])
                return false;
        return true;
    };
    auto conserved = [&](int a) { return same((a + 1) % 3, (a + 2) % 3); };
    std::vector<Magnetic> cumulants;
    std::vector<int> orders;
    int degree = 0, axis = -1;
    if (input.contains("thermal_cumulants")) {
        const auto &spec = input.at("thermal_cumulants");
        orders = spec.at("orders").get<std::vector<int>>();
        for (auto k : orders) {
            if (n > cap - k)
                throw std::invalid_argument(
                    "abstract_graphs cumulants require thermal order plus cumulant order <=16 for "
                    "spin half or <=12 for higher spins");
            if (!(k % 2))
                degree = std::max(degree, k);
        }
        for (auto &q : spec.at("probes")) {
            auto &op = cumulants.emplace_back(parse(q));
            if (!commutes(op, p))
                throw std::invalid_argument(
                    "abstract_graphs cumulants require conserved uniform spin or moment probes");
            for (int i = 0; i < 3; ++i)
                if (op.axes.front()[i])
                    axis = i;
        }
    }
    if (response && !std::all_of(sources.begin(), sources.end(),
                                 [&](const Magnetic &q) { return commutes(q, p); })) {
        if (field > 2)
            throw std::invalid_argument(
                "Integer abstract_graphs requires a conserved uniform source for higher derivatives. "
                "Try limits={\"thermal_graph_kernel\": \"general\"} for this measurement.");
        p.kubo = true;
    }
    // A zero source commutes even if no spin direction is conserved.
    // It needs neither a conserved-axis trace nor any nonzero derivative.
    if (response && !p.kubo &&
        std::any_of(sources.begin(), sources.end(), [](const auto &q) {
            return !q.axes.front().isZero(0);
        }))
        p.field = field;
    int active = 0;
    auto collect = [&](const Magnetic &q) {
        for (auto &v : q.axes)
            for (int a = 0; a < 3; ++a)
                if (v[a])
                    active |= 1 << a;
    };
    if (p.equal)
        for (const auto &q : structure_probes(input))
            collect(parse(q));
    // A global pi rotation about a coordinate axis makes all off-diagonal
    // spin products odd. Only diagonal entries require a trace pass.
    for (auto &b : bonds)
        for (int i = 0; i < 3; ++i)
            if (b.diagonal[i] != 0)
                active |= 1 << i;
    std::vector<Magnetic> fisher_channels;
    fisher_request(input, [&](const json &q) {
        fisher_channels.push_back(parse(q));
        collect(fisher_channels.back());
    });
    p.qfi = !fisher_channels.empty();
    std::vector<Magnetic> moment_channels;
    auto requested = frequency_request(input, n, [&](const json &q) {
        moment_channels.push_back(parse(q));
        collect(moment_channels.back());
    });
    for (int k : requested)
        if (k)
            p.powers.push_back(k);
    p.equal |= !bonds.empty() || requested.contains(0);
    // Spatial pairs have their own list. The uniform list may be empty.
    if (response || p.kubo)
        for (auto &q : sources)
            collect(q);
    // At most one inequivalent axis can commute unless all three do.
    // Combine with a scalar trace where possible. Spatial tables keep
    // their original support bound, even when N+k exceeds the pair cap.
    bool separate = degree && axis >= 0 && (p.qfi || p.equal || p.kubo || !p.powers.empty());
    if (degree && axis >= 0 && !separate) {
        p.order = n + degree;
        p.field = std::max(p.field, degree);
        active |= 1 << axis;
    }
    if (!active) {
        int best = 2;
        for (int a = 0; a < 3; ++a)
            if (conserved(a))
                best = a;
        active = 1 << best;
    }
    struct Channel {
        int mask;
        Summary result;
        Real dot(const Vec3 &a, const Vec3 &b) const {
            Real x = 0;
            for (int i = 0; i < 3; ++i)
                if (mask >> i & 1)
                    x += a[i] * b[i];
            return x;
        }
    };
    std::vector<Channel> parts;
    json axes = json::array();
    for (int a = 0; a < 3; ++a)
        if (active >> a & 1) {
            std::string label;
            int mask = 0;
            for (int b = 0; b < 3; ++b)
                if (same(a, b)) {
                    mask |= 1 << b;
                    label += "xyz"[b];
                }
            active &= ~mask;
            auto req = p;
            for (auto &c : req.exchange)
                c = {c[(a + 1) % 3], c[(a + 2) % 3], c[a]};
            // A simultaneous equal-time measurement may point along a different
            // axis from the uniform field source. Keep its trace source-free.
            if (!conserved(a) && req.field)
                req.field = 0;
            auto t = solve(m, req, progress);
            axes.push_back({{"axes", label},
                            {"conserves_magnetization", conserved(a)},
                            {"phases", t.seconds},
                            {"traces", t.traces + t.words},
                            {"hits", t.hits}});
            parts.push_back({mask, std::move(t)});
        }
    if (p.field) {
        auto it = std::find_if(parts.begin(), parts.end(),
                               [](auto &s) { return s.result.uniform.size() > 1; });
        if (it == parts.end())
            throw std::invalid_argument("abstract_graphs requires a conserved field");
        std::iter_swap(parts.begin(), it);
    }
    auto &r = parts.front().result;
    for (auto it = parts.begin() + 1; it != parts.end(); ++it)
        combine_graph_work(r, it->result);
    graph_stats(out, r);
    out["abstract_graphs"]["axis_passes"] = axes;
    auto add = [&](const std::string &name, const Series &s) {
        out["series"][name + "_per_cell"] = encode_series(s, "beta", "per translation cell");
        out["series"][name + "_per_site"] =
            encode_series((Real(1) / sites) * s, "beta", "per spin site, averaged over the basis");
    };
    std::vector<Real> powers(p.total() + 1, 1);
    for (int j = 1; j <= p.total(); ++j)
        powers[j] = powers[j - 1] * scale;
    Series logZ(n);
    logZ.c[0] = sites * std::log(Real(m.atoms.front().twice_spin+1));
    for (int j = 1; j <= n; ++j)
        logZ.c[j] = r.uniform[0][j].convert_to<Real>() * powers[j] / factorial(j);
    auto energy = Real(-1) * logZ.derivative();
    add("log_partition", logZ);
    add("energy", energy);
    add("heat_capacity_over_kB", logZ.derivative().derivative().shifted(2));
    add("entropy_over_kB", logZ + energy.shifted(1));
    if (!cumulants.empty()) {
        Summary extra;
        if (separate) {
            auto req = p;
            req.qfi = req.equal = req.kubo = false;
            req.powers.clear();
            req.order = n + degree;
            req.field = degree;
            for (auto &c : req.exchange)
                c = {c[(axis + 1) % 3], c[(axis + 2) % 3], c[axis]};
            extra = solve(m, req, progress);
            if (!std::equal(r.uniform[0].begin(), r.uniform[0].end(), extra.uniform[0].begin()))
                throw std::logic_error("cumulant partition prefix disagrees");
            graph_stats(out["abstract_graphs"]["cumulant_pass"], extra);
            out["finite_traces"] = r.traces + r.words + extra.traces + extra.words;
        }
        const auto &u = separate ? extra : r;
        auto &info = out["thermal_cumulants"];
        info = {{"orders", orders},
                {"names", json::array()},
                {"trace_order", separate ? n + degree : p.order},
                {"convention", "derivatives at t=0 of log Tr[exp(t M) exp(-beta H)]"}};
        for (std::size_t j = 0; j < cumulants.size(); ++j) {
            info["names"].push_back(cumulants[j].name);
            Real strength = cumulants[j].axes.front().squaredNorm() / (z * z);
            for (int k : orders) {
                Series s(n);
                if (!(k % 2) && strength) {
                    Real norm = std::pow(strength, k / 2);
                    for (int l = 0; l <= n; ++l)
                        s.c[l] = norm * u.uniform.at(k).at(l).convert_to<Real>() * powers[l] /
                                 factorial(l);
                }
                add("cumulant_" + std::to_string(j) + "_" + std::to_string(k), s);
            }
        }
    }
    auto amplitude = [&](const Row &row, int j, bool kubo) {
        return row[j].convert_to<Real>() * powers[j] / factorial(j + (kubo ? 2 : 1)) /
               (kubo ? z * z : units.pair);
    };
    auto spatial = [&](const std::vector<Magnetic> &channels, bool kubo, int power = 0,
                       bool qfi = false) {
        int last = kubo ? n - 2 : n;
        StaticResult s;
        s.periodic_dimensions = m.dimension;
        s.derivative = Series(last);
        s.clusters = r.fits;
        s.graph_hits = r.hits;
        s.max_states = r.states;
        s.max_workspace = r.workspace;
        s.workers = r.threads;
        std::vector<std::vector<int>> ids(channels.size(), std::vector<int>(sites, -1));
        for (int i = 0; i < int(channels.size()); ++i) {
            const auto &a = channels[i];
            if (a.name.empty() ||
                std::find(s.channels.begin(), s.channels.end(), a.name) != s.channels.end())
                throw std::invalid_argument("thermal covariance requires unique nonempty names");
            s.channels.push_back(a.name);
            for (int t = 0; t < sites; ++t)
                if (!a.axes[t].isZero(0)) {
                    ids[i][t] = int(s.components.size());
                    s.components.push_back({i, "spin_" + std::to_string(t), m.atoms[t].position});
                    s.means.emplace_back(last + 1);
                }
        }
        for (auto &part : parts)
            for (const auto &[key, row] : (qfi     ? part.result.qfi
                                           : kubo  ? part.result.kubo
                                           : power ? part.result.moments.at(power)
                                                   : part.result.equal))
                for (int i = 0; i < int(channels.size()); ++i)
                    for (int j = 0; j < int(channels.size()); ++j) {
                        int a = ids[i][key.a], b = ids[j][key.b];
                        if (a < 0 || b < 0)
                            continue;
                        Real dot = part.dot(channels[i].axes[key.a], channels[j].axes[key.b]);
                        if (!dot)
                            continue;
                        auto &v = s.covariance[{a, b, key.displacement}];
                        v.resize(last + 1);
                        for (int l = 0; l <= last; ++l)
                            v[l] += dot * powers[power] * amplitude(row, l, kubo) /
                                    (qfi ? fisher::scale : 1);
                    }
        return s;
    };
    run_static_json<Magnetic>(
        out, input, limits, sites, parse,
        [&](const StaticRequest<Magnetic> &req) { return spatial(req.correlations, false); });
    if (input.contains("static_structure"))
        out["static_calculation"]["enumeration_reduction"] =
            "abstract graphs with ordered insertions";
    if (p.qfi) {
        encode_fisher(out, spatial(fisher_channels, false, 0, true));
        out[qfi_key]["shared_trace_order"] = p.total();
    }
    encode_thermal_moments(out, requested,
                           [&](int k) { return spatial(moment_channels, false, k); });
    for (int k : requested)
        out["thermal_frequency_moments"]["calculations"][std::to_string(k)]["shared_trace_order"] =
            p.total();
    if (sources.empty())
        return;
    ThermalResult t;
    t.finite_traces = r.traces + r.words;
    t.largest_cluster_states = r.states;
    for (const auto &q : sources) {
        t.names.push_back(q.name);
        t.expectations.emplace_back(n - 1);
    }
    for (auto &b : bonds) {
        auto &edge = m.bonds[b.edge];
        auto &series = t.expectations.at(b.source);
        for (auto &part : parts) {
            auto it = part.result.equal.find({edge.a, edge.b, edge.displacement});
            if (it == part.result.equal.end())
                continue;
            auto coefficient = part.dot(b.diagonal, Vec3::Ones());
            for (int l = 0; l < n; ++l)
                series.c[l] += coefficient * amplitude(it->second, l, false);
        }
    }
    auto chi = [&](int i, int j) {
        Series c(n - 1);
        if (p.kubo) {
            for (auto &part : parts)
                for (auto &[key, row] : part.result.kubo) {
                    Real dot = part.dot(sources[i].axes[key.a], sources[j].axes[key.b]);
                    for (int k = 0; k <= n - 2; ++k)
                        c.c[k + 1] += dot * amplitude(row, k, true);
                }
        } else {
            Real dot = sources[i].axes[0].dot(sources[j].axes[0]);
            if (!dot)
                return c;
            for (int k = 0; k <= n - 2; ++k)
                c.c[k + 1] =
                    dot * r.uniform[2][k].convert_to<Real>() * powers[k] / factorial(k) / (z * z);
        }
        return c;
    };
    if (field > 2)
        for (int k = 1; k <= field; ++k) {
            auto &s = t.field_derivatives.emplace_back(n);
            if (k % 2)
                continue;
            Real factor = std::pow(sources[0].axes[0].squaredNorm() / (z * z), k / 2);
            if (!factor)
                continue;
            for (int l = 0; l <= n - k; ++l)
                s.c[l + k] = factor * r.uniform[k][l].convert_to<Real>() * powers[l] / factorial(l);
        }
    if (multi) {
        if (selected)
            for (auto [i, j] : *selected)
                t.selected_susceptibilities[{i, j}] = chi(i, j);
        else {
            t.susceptibilities.resize(sources.size(), std::vector<Series>(sources.size()));
            for (int i = 0; i < int(sources.size()); ++i)
                for (int j = i; j < int(sources.size()); ++j)
                    t.susceptibilities[i][j] = chi(i, j);
        }
        thermal_output(out, t, add);
        spatial_response(out, input, n, sites, [&](const std::vector<json> &qs, std::size_t) {
            std::vector<Magnetic> channels;
            for (auto &q : qs)
                channels.push_back(parse(q));
            return spatial(channels, true);
        });
    } else {
        field_output(out, t, add);
        add("observable", t.expectations[0]);
        add("susceptibility", chi(0, 0));
        out["source_convention"] = "H(source)=H-source*Q; susceptibility=d<Q>/d(source)";
    }
}
} // namespace glc
