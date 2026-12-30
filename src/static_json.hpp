#pragma once
#include "glc/static_response.hpp"
#include "json_values.hpp"
#include <chrono>

namespace glc {
inline void encode_probe_reuse(json &data, const StaticResult &result) {
    if (result.placements) {
        data["placements"] = result.placements;
        data["batch_hits"] = result.batch_hits;
        data["symmetry_hits"] = result.symmetry_hits;
    }
}
inline bool has_static_request(const json &j) {
    return j.contains("static_response") || j.contains("static_structure");
}
template <class Probe, class Parse, class Solve>
void run_static_json(json &out, const json &j, Limits limits, std::optional<int> spins, Parse parse,
                     Solve solve) {
    if (!has_static_request(j))
        return;
    const bool thermal = j.at("expansion").at("kind") == "high_temperature";
    auto start = std::chrono::steady_clock::now();
    auto keys = [](const json &o, std::initializer_list<std::string_view> allowed) {
        if (!o.is_object())
            throw std::invalid_argument("static request must be an object");
        for (auto &[k, v] : o.items())
            if (std::find(allowed.begin(), allowed.end(), k) == allowed.end())
                throw std::invalid_argument("unsupported static option: " + k);
    };
    StaticRequest<Probe> req;
    std::vector<HoppingKey> pairs;
    req.limits = limits;
    auto l = j.value("limits", json::object());
    if (l.contains("max_local_workspace_bytes")) {
        auto &b = l.at("max_local_workspace_bytes");
        if (!b.is_number_integer() || b <= 0)
            throw std::invalid_argument("invalid static workspace budget");
        req.workspace_bytes = b.get<std::size_t>();
    }
    if (j.contains("static_response")) {
        auto &s = j.at("static_response");
        keys(s, {"A", "B", "a_power", "b_power", "kind", "wavevector", "method"});
        if (s.contains("method")) {
            if (!s.at("method").is_string())
                throw std::invalid_argument("static response method must be a string");
            req.method = s.at("method").get<std::string>();
        }
        if (!s.contains("A") && !s.contains("B"))
            throw std::invalid_argument("static_response requires A or B");
        if (s.contains("A"))
            req.A = parse(s.at("A"));
        if (s.contains("B"))
            req.B = parse(s.at("B"));
        auto power = [&](const char *key) {
            if (!s.contains(key))
                return 0;
            if (!s.at(key).is_number_integer() || (s.at(key) != 0 && s.at(key) != 1))
                throw std::invalid_argument("static source power must be zero or one");
            return s.at(key).get<int>();
        };
        if (s.contains("wavevector")) {
            Vec3 q = vec(s.at("wavevector"));
            if (!req.A)
                throw std::invalid_argument("a static wavevector requires A");
            if (limits.abstract_graphs)
                req.wavevector = q;
            for (int i = 0; i < 3; ++i) {
                Real x = std::remainder(q[i], Real(1));
                if (!std::isfinite(x) ||
                    (!limits.abstract_graphs && x != 0 && std::abs(x) != Real(.5)))
                    throw std::invalid_argument(
                        "static wavevector must be integer or half integer");
                req.parity[i] = std::abs(x) == Real(.5);
            }
        }
        req.a_power = power("a_power");
        req.b_power = power("b_power");
        auto kind = s.value("kind", "field");
        if (kind != "field" && kind != "twist" && kind != "derivative")
            throw std::invalid_argument("static response kind must be field, twist or derivative");
    }
    if (j.contains("static_structure")) {
        auto &s = j.at("static_structure");
        keys(s, {"probes", "momenta", "pairs"});
        if (s.contains("pairs")) {
            if (!s.at("pairs").is_array())
                throw std::invalid_argument("static_structure pairs must be an array");
            auto integer = [](const json &x) {
                if (!x.is_number_integer() || x < std::numeric_limits<int>::min() ||
                    x > std::numeric_limits<int>::max())
                    throw std::invalid_argument("static pair requires integer indices and cells");
                return x.get<int>();
            };
            int dim = j.at("model").value("dimension", 1);
            for (auto &q : s.at("pairs")) {
                keys(q, {"a", "b", "delta"});
                if (!q.contains("a") || !q.contains("b") || !q.contains("delta"))
                    throw std::invalid_argument("static pair requires a, b and delta");
                auto &d = q.at("delta");
                if (!d.is_array() || d.empty() || d.size() > 3)
                    throw std::invalid_argument("static pair delta needs one to three integers");
                Cell cell{};
                for (int k = 0; k < int(d.size()); ++k) {
                    cell[k] = integer(d[k]);
                    if (k >= dim && cell[k])
                        throw std::invalid_argument("static pair outside periodic dimensions");
                }
                int a = integer(q.at("a")), b = integer(q.at("b"));
                if (a < 0 || b < 0)
                    throw std::invalid_argument("static pair component index out of range");
                pairs.push_back({a, b, cell});
            }
        }
        if (!s.at("probes").is_array() || s.at("probes").empty())
            throw std::invalid_argument("static_structure requires probes");
        for (const auto &q : s.at("probes")) {
            if (thermal && !q.contains("name")) {
                auto named = q;
                named["name"] = "probe_" + std::to_string(req.correlations.size());
                req.correlations.push_back(parse(named));
            } else
                req.correlations.push_back(parse(q));
        }
    }
    StaticResult result = solve(req);
    if (limits.symmetry && limits.symmetry->inspect_only)
        return;
    auto &data = out["static_calculation"];
    data = {{"worker_threads", result.workers},
            {"enumeration", encode_enumeration(result.enumeration)},
            {"finite_solves", result.clusters},
            {"graph_hits", result.graph_hits},
            {"pruned_bridge_clusters", result.pruned_bridges},
            {"rejected_bridge_extensions", result.rejected_extensions},
            {"compact_solves", result.compact_solves},
            {"removed_source_rows", result.removed_source_rows},
            {"max_states", result.max_states},
            {"largest_dense_workspace_estimate", result.max_workspace},
            {"seconds",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()}};
    encode_probe_reuse(data, result);
    if (j.at("expansion").at("kind") == "ising")
        data["algorithm"] = limits.abstract_graphs ? "abstract_graphs"
                            : result.used_sites    ? "sites"
                                                   : "clusters";
    if (limits.abstract_graphs) {
        data["enumeration_reduction"] = out.contains("inverse_response")
                                            ? "spanning bond subsets of induced graphs"
                                            : "induced site graphs";
        data["embeddings"] = result.abstract_embeddings;
        data["subtractions"] = result.abstract_subtractions;
    }
    if (thermal && !limits.abstract_graphs)
        data["enumeration_reduction"] = "translation classes with ordered insertions";
    if (thermal && limits.thermal_products)
        data["kernel"] = result.method;
    auto add = [&](std::string key, const Series &c) {
        out["series"][key + "_per_cell"] = encode_series(c, "lambda", "per translation cell");
        if (spins)
            out["series"][key + "_per_site"] =
                encode_series((Real(1) / *spins) * c, "lambda", "per physical spin");
    };
    if (j.contains("static_response")) {
        data["method"] = out.contains("inverse_response") ? "inverse_response" : result.method;
        auto kind = j.at("static_response").value("kind", "field");
        out["static_response"] = {{"kind", kind},
                                  {"a_power", req.a_power},
                                  {"translation_parity", req.parity},
                                  {"b_power", req.b_power},
                                  {"convention", "H=H0+lambda V+h lambda^a A+(h^2/2) lambda^b B"}};
        if (req.wavevector) {
            auto q = *req.wavevector;
            out["static_response"]["wavevector"] = {q[0], q[1], q[2]};
            for (int i = 0; i < 3; ++i)
                if (std::remainder(q[i] * 2, Real(1)) != 0)
                    out["static_response"].erase("translation_parity");
        }
        add("energy_derivative", result.derivative);
        add("energy_second_derivative", result.second_derivative);
        if (kind == "field")
            add("susceptibility", (-Real(1)) * result.second_derivative);
        if (kind == "twist")
            add("stiffness", result.second_derivative);
    }
    if (!j.contains("static_structure"))
        return;
    auto &s = out["static_structure"];
    s["channels"] = result.channels;
    s["components"] = s["covariance"] = s["momenta"] = json::array();
    s["convention"] =
        "ordered connected <Q_a(0)^dagger Q_b(R)>, Fourier phase +2 pi i q.(R+r_b-r_a)";
    s["normalization"] = spins ? "Fourier tensor per physical spin" : "Fourier tensor per cell";
    for (const auto &v : result.components)
        s["components"].push_back({{"channel", v.channel},
                                   {"id", v.id},
                                   {"position", {v.position[0], v.position[1], v.position[2]}}});
    auto coefficients = [](const auto &row) {
        json c = json::array();
        for (auto z : row)
            c.push_back(complex_number(z));
        return c;
    };
    s["means"] = json::array();
    for (auto &row : result.means)
        s["means"].push_back({{"known_order", row.size() - 1}, {"coefficients", coefficients(row)}});
    if (j.at("static_structure").contains("pairs")) {
        s["correlations"] = json::array();
        s["correlation_convention"] = "full ordered <Q_a(0)^dagger Q_b(delta)> per component pair";
        for (auto &k : pairs) {
            auto row = result.correlation(k.a, k.b, k.displacement);
            s["correlations"].push_back({{"a", k.a}, {"b", k.b}, {"delta", k.displacement},
                                        {"known_order", row.size() - 1},
                                        {"coefficients", coefficients(row)}});
        }
    }
    for (auto &[k, row] : result.covariance) {
        auto c = coefficients(row);
        s["covariance"].push_back(
            {{"a", k.a}, {"b", k.b}, {"delta", k.displacement}, {"coefficients", c}});
    }
    auto qs = j.at("static_structure")
                  .value("momenta",
                         j.at("expansion").value("momenta", json::array({json::array({0, 0, 0})})));
    if (!qs.is_array())
        throw std::invalid_argument("static momenta must be an array");
    for (const auto &q : qs) {
        auto series = result.tensor(vec(q));
        for (auto &v : series)
            v /= Real(spins.value_or(1));
        json names = json::array();
        for (int i = 0; i < int(result.channels.size()); ++i) {
            Series c(series.size() - 1);
            for (int n = 0; n < int(series.size()); ++n)
                c.c[n] = checked_real(series[n](i, i), "static structure factor");
            auto key = "static_structure_q" + std::to_string(s["momenta"].size()) + "_probe" +
                       std::to_string(i);
            out["series"][key] =
                encode_series(c, thermal ? "beta" : "lambda", s.at("normalization").get<std::string>());
            names.push_back(key);
        }
        s["momenta"].push_back(
            {{"q", q}, {"series_keys", names}, {"tensor_series", encode_matrices(series)}});
    }
}
} // namespace glc
