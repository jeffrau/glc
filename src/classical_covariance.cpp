#include "classical_graphs.hpp"
#include "moment_json.hpp"
#include "static_json.hpp"

// Static operators have no factor of beta. A single support carries its
// mean and coincident second moment. Two different placements carry only
// their covariance. In both cases subtract the product of the means on the
// finite graph, before taking linked weights.
namespace glc::classical {
namespace {
using Kernel = Evaluator<Real>;
using Support = Kernel::Support;
using Edge = Support::Edge;
using Values = Row<Real>;

// Separate each translated sum into physical components before removing
// source-only links. Keep constant means even for probes with no fluctuations.
std::vector<Marker> split(const json &model, const Settings &cfg, PreparedSpins<Real> &m,
                          StaticResult &out, Space &space) {
    std::vector<Marker> markers;
    auto position = [&](int i) { return vec(model.at("sites")[i].at("position")); };
    auto add = [&](int channel, std::string id, Vec3 center, std::vector<Site> sites,
                   Poly<Real> f) {
        if (f.empty())
            return;
        require(out.components.size() < INT_MAX, "too many static components");
        const int index = int(out.components.size());
        out.components.push_back({channel, std::move(id), center});
        space.keep(cfg.order + 1, 2 * sizeof(Complex), "component means");
        auto &mean = out.means.emplace_back(cfg.order + 1);
        auto c = f.find(Powers(f.begin()->first.size()));
        if (c != f.end()) {
            mean[0] = c->second;
            f.erase(c);
        }
        if (!f.empty())
            markers.push_back({index, channel, std::move(sites), std::move(f)});
    };
    for (int i = 0; i < int(cfg.probes.size()); ++i) {
        const auto &q = cfg.probes[i];
        auto name = q.at("name").get<std::string>();
        require(!name.empty() &&
                    std::find(out.channels.begin(), out.channels.end(), name) == out.channels.end(),
                "static probes require unique nonempty names");
        out.channels.push_back(name);
        if (q.at("kind") != "bond") {
            for (int j = 0; j < int(m.sites.size()); ++j) {
                add(i, "spin_" + std::to_string(j), position(j), {{{}, j}},
                    std::move(m.sites[j].terms[i + 1]));
            }
        } else {
            // Canonical link order can reverse the input. Restore the original
            // anchor and tensor legs together. The cell difference then refers
            // to the original stored links, including those crossing a cell.
            for (int j = 0; j < int(m.original.size()); ++j) {
                auto target = m.original[j];
                auto &e = m.links.at(target.index);
                auto f = std::move(e.terms[i + 1]);
                if (f.empty())
                    continue;
                int a = e.a, b = e.b;
                Cell delta = e.delta;
                if (target.reverse) {
                    Poly<Real> flipped;
                    for (auto &[key, value] : f) {
                        auto powers = key;
                        std::rotate(powers.begin(), powers.begin() + m.sites[a].n, powers.end());
                        flipped.emplace(std::move(powers), value);
                    }
                    std::swap(a, b);
                    delta = Cell{} - delta;
                    f = std::move(flipped);
                }
                Vec3 center = thermal_detail::bond_center(position(a), position(b), delta);
                add(i, "bond_" + std::to_string(j), center, {{{}, a}, {delta, b}}, std::move(f));
            }
        }
    }
    for (auto &s : m.sites)
        s.terms.resize(1);
    for (auto &e : m.links)
        e.terms.resize(1);
    m.channels = 1;
    std::erase_if(m.links, [](const auto &e) { return e.terms[0].empty(); });
    m.geo.terms.clear();
    for (auto &e : m.links)
        m.geo.terms.push_back({{{{}, e.a}, {e.delta, e.b}}});
    require(m.links.size() + markers.size() < INT_MAX, "too many marked supports");
    for (auto &q : markers)
        m.geo.terms.push_back({q.sites});
    return markers;
}

// Independent finite-power control. Multiply the final monomials by
// the selected insertions and integrate each site in the bare measure.
Values direct_moment(const Kernel &kernel, const Support &c, const Table<Real> &powers,
                     const std::vector<Edge> &probes) {
    auto sum = kernel.r.zero(), error = kernel.r.zero();
    auto integrate = [&](auto &self, std::size_t i, const Powers &k, Real scale,
                         const Values &row) -> void {
        if (i < probes.size()) {
            auto e = probes[i];
            for (const auto &[p, coefficient] : kernel.bonds[e.id]) {
                Powers key = k;
                std::size_t t = 0;
                for (int v : {e.a, e.b})
                    if (v >= 0)
                        for (int j = c.offset[v]; j < c.offset[v + 1]; ++j)
                            key[j] = add_power(key[j], p[t++]);
                self(self, i + 1, key, scale * coefficient[0], row);
            }
            return;
        }
        for (std::size_t j = 0; j < c.sites.size() && scale != 0; ++j)
            scale *= bare<Real>(Powers(k.begin() + c.offset[j], k.begin() + c.offset[j + 1]));
        for (std::size_t j = 0; j < row.size(); ++j)
            accumulate<Real>(sum[j], error[j], row[j] * scale);
    };
    for (auto &[k, v] : powers)
        integrate(integrate, 0, k, 1, v);
    for (std::size_t j = 0; j < sum.size(); ++j)
        sum[j] += error[j];
    return sum;
}

Values finite(const Kernel &kernel, const Cluster &cluster, Space &space) {
    const auto &ring = kernel.r;
    Support c(kernel.m, cluster);
    const auto a = c.edges[c.edges.size() - 1],
               b = c.edges.size() > 1 ? c.edges[c.edges.size() - 2] : a;
    const bool two = c.edges.size() > 1 && b.id >= int(kernel.m.links.size());
    c.edges.resize(c.edges.size() - (two ? 2 : 1));
    const Edge left = two ? b : a, right = a;
    Table<Real> powers;
    if (kernel.reference)
        powers = kernel.direct_powers(c, space);
    auto moment = [&](std::initializer_list<Edge> probes) {
        if (kernel.reference)
            return direct_moment(kernel, c, powers, probes);
        const auto base = space.used;
        Support copy = c;
        copy.edges.insert(copy.edges.end(), probes);
        auto z = kernel.contract(std::move(copy), space);
        space.used = base;
        return z;
    };
    // Every contraction has exactly the same denominator. Onsite z and
    // sign-bond cosh factors cancel in these ratios, even on disconnected H.
    auto inverse = ring.function(moment({}), false);
    auto mean = ring.multiply(moment({left}), inverse);
    auto other = two ? ring.multiply(moment({right}), inverse) : mean;
    auto pair = ring.multiply(moment({left, right}), inverse);
    auto product = ring.multiply(mean, other);
    Values result(2 * ring.length);
    for (std::size_t i = 0; i < ring.length; ++i) {
        if (!two)
            result[2 * i] = mean[i];
        result[2 * i + 1] = pair[i] - product[i];
        if (!std::isfinite(result[2 * i]) || !std::isfinite(result[2 * i + 1]))
            throw std::overflow_error("nonfinite classical covariance");
    }
    return result;
}

StaticResult evaluate(const json &model, const Settings &cfg, Progress progress, json &diagnostics,
                      bool inspect) {
    Space shared{cfg.limits.max_dense_workspace_bytes};
    SeriesRing<Real> ring(cfg.order, 0, 2, shared);
    shared.check(checked_product(cfg.probes.size(), cfg.probes.size()),
                 ring.length * sizeof(Complex), "static tensor");
    PreparedSpins<Real> m(model, cfg, shared, true);
    StaticResult out;
    out.periodic_dimensions = model.at("dimension").get<int>();
    out.derivative = Series(cfg.order);
    auto markers = split(model, cfg, m, out, shared);
    diagnostics = {{"marked_supports", 0}, {"nonzero_marker_types", markers.size()}};
    symmetry_plan(model, cfg, m, inspect, markers);
    if (m.info.contains("symmetry"))
        diagnostics["symmetry"] = m.info["symmetry"];
    if (inspect || markers.empty())
        return out;
    Kernel kernel(m, ring, shared, cfg.reference);
    const auto first = int(m.links.size());
    if (cfg.reference)
        kernel.bonds.resize(first);
    Insertions rules;
    for (const auto &q : markers) {
        rules.legs = std::max(rules.legs, int(q.sites.size()));
        int parity = 1;
        if (q.sites.size() == 1) {
            auto odd = [](const Powers &p) {
                return int(std::accumulate(p.begin(), p.end(), 0u) & 1);
            };
            parity = odd(q.polynomial.begin()->first);
            for (const auto &[key, value] : q.polynomial)
                if (odd(key) != parity) {
                    parity = -1;
                    break;
                }
        }
        rules.parity.push_back(parity);
        auto &factor = kernel.bonds.emplace_back();
        for (const auto &[p, v] : q.polynomial)
            entry(factor, p, ring, shared, "static probe polynomial")[0] = v;
    }
    auto means_error = out.means;
    for (auto &r : means_error)
        std::fill(r.begin(), r.end(), Complex{});
    decltype(out.covariance) errors;
    auto assemble = [&](const Cluster &c, const Values &weight, Space &support, std::size_t) {
        const thermal_detail::Placement placement(c, first, thermal_detail::marker_count(c, first));
        auto i = markers.at(placement.left).component, j = markers.at(placement.right).component;
        if (placement.coincident)
            for (std::size_t k = 0; k < ring.length; ++k)
                detail::add_compensated(out.means[i][k], means_error[i][k], weight[2 * k]);
        placement.pairs(i, j, [&](HoppingKey key, bool) {
            if (!out.covariance.contains(key))
                support.keep(2, 128 + sizeof(Complex) * ring.length, "real-space covariance rows");
            auto &sum = out.covariance.try_emplace(key, ring.length).first->second;
            auto &err = errors.try_emplace(key, ring.length).first->second;
            for (std::size_t k = 0; k < ring.length; ++k)
                detail::add_compensated(sum[k], err[k], weight[2 * k + 1]);
        });
    };
    auto stats = linked(
        cfg, m, ring, shared, std::move(progress), rules,
        [&](const Cluster &c, Space &space) { return finite(kernel, c, space); }, assemble);
    auto finish = [](auto &row, const auto &err) {
        for (std::size_t i = 0; i < row.size(); ++i) {
            row[i] += err[i];
            if (!std::isfinite(double(row[i].real())))
                throw std::overflow_error(
                    "classical static coefficients exceed JSON numeric range");
        }
    };
    for (std::size_t i = 0; i < out.means.size(); ++i)
        finish(out.means[i], means_error[i]);
    for (auto &[key, v] : out.covariance)
        finish(v, errors.at(key));
    out.enumeration = stats.enumeration;
    out.workers = cfg.limits.threads;
    out.clusters = m.info["evaluated_weights"].get<std::size_t>();
    out.graph_hits = m.info["cache_hits"].get<std::size_t>();
    out.max_workspace = m.info["worker_bytes_estimate"].get<std::size_t>();
    diagnostics = {{"kernel", m.info.at("kernel")},
                   {"marked_supports", stats.clusters},
                   {"stored_supports", m.info["stored_supports"]},
                   {"orbit_enumeration", m.info["orbit_enumeration"]},
                   {"grouping_workers", m.info["grouping_workers"]},
                   {"nonzero_marker_types", markers.size()},
                   {"supports_by_size", m.info["supports_by_size"]},
                   {"max_worker_table_rows", m.info["max_worker_table_rows"]},
                   {"support_bytes_estimate", m.info["support_bytes_estimate"]},
                   {"shared_bytes_estimate", m.info["shared_bytes_estimate"]},
                   {"forbidden_weight_relative_residual", stats.residual},
                   {"phase_seconds", stats.phases}};
    if (m.info.contains("symmetry"))
        diagnostics["symmetry"] = m.info["symmetry"];
    return out;
}
} // namespace

void kubo(json &out, const json &input, const Settings &cfg, Progress progress) {
    const auto &model = input.at("model");
    spatial_response(out, input, cfg.order, int(model.at("sites").size()),
                     [&](const std::vector<json> &probes, std::size_t n) {
                         Settings settings = cfg;
                         settings.probes = probes;
                         settings.order = int(n);
                         settings.selected.reset();
                         json diagnostics;
                         return evaluate(model, settings, progress, diagnostics, false);
                     });
}

json spatial(const json &input, const Settings &cfg, Progress progress, bool inspect) {
    json extra = {{"series", json::object()}}, diagnostics;
    const auto &model = input.at("model");
    run_static_json<json>(
        extra, input, cfg.limits, int(model.at("sites").size()), [](const json &q) { return q; },
        [&](const StaticRequest<json> &req) {
            Settings spatial = cfg;
            spatial.probes = req.correlations;
            return evaluate(model, spatial, progress, diagnostics, inspect);
        });
    extra["static_calculation"]["classical"] = std::move(diagnostics);
    return extra;
}
} // namespace glc::classical
