#pragma once
#include "glc/static_response.hpp"
#include "json_values.hpp"
#include "thermal_json.hpp"
#include <set>

namespace glc {
inline json encode_moment_row(const std::vector<Complex> &row) {
    json values = json::array(), tails = json::array();
    bool extra = false;
    for (auto z : row) {
        if (!std::isfinite(double(z.real())) || !std::isfinite(double(z.imag())))
            throw std::overflow_error("thermal row outside JSON number range");
        values.push_back(complex_number(z));
#ifndef GLC_QUAD
        // Binary128 JSON already preserves the full token. Only the
        // ordinary binary64 serialization needs a separate low part.
        Complex tail = z - Complex(double(z.real()), double(z.imag()));
        extra |= tail != Complex{};
        tails.push_back(complex_number(tail));
#endif
    }
    json data = {{"coefficients", std::move(values)}};
    if (extra)
        data["residuals"] = std::move(tails);
    return data;
}

// Share the displacement and component layout with equal-time correlations.
// The native uniform series is the q=0 sum of the same connected weights.
template <class Solve>
void spatial_response(json &out, const json &input, std::size_t n, std::optional<int> spins,
                      Solve solve) {
    const auto pairs = thermal_pairs(input, "spatial_susceptibilities");
    if (!pairs)
        return;
    if (n < 2)
        throw std::invalid_argument("spatial susceptibility requires order >= 2");
    std::set<std::size_t> selected;
    std::map<std::pair<std::size_t, std::size_t>, Series> totals;
    for (auto [i, j] : *pairs) {
        selected.insert(i);
        selected.insert(j);
        totals.try_emplace(std::pair{i, j}, n - 1);
    }
    std::vector<std::size_t> ids(selected.begin(), selected.end());
    std::vector<json> probes;
    for (auto i : ids)
        probes.push_back(input.at("observables").at(i));
    auto result = solve(probes, n - 2);
    auto &thermal = out.at("thermal_response");
    auto &data = out["spatial_susceptibilities"];
    data = {{"channels", thermal.at("names")},
            {"components", json::array()},
            {"pairs", *pairs},
            {"covariance", json::array()},
            {"known_order", n - 1},
            {"convention", "connected Kubo susceptibility per cell, phase +2 pi i q.(R+r_b-r_a)"},
            {"finite_solves", result.clusters},
            {"graph_hits", result.graph_hits},
            {"max_states", result.max_states},
            {"largest_dense_workspace_estimate", result.max_workspace}};
    if (result.method == "local_product_graph")
        data["kernel"] = result.method;
    for (const auto &v : result.components)
        data["components"].push_back({{"channel", ids.at(v.channel)},
                                      {"id", v.id},
                                      {"position", {v.position[0], v.position[1], v.position[2]}}});
    for (auto &[k, row] : result.covariance) {
        auto i = ids.at(result.components.at(k.a).channel),
             j = ids.at(result.components.at(k.b).channel);
        auto it = totals.find(std::minmax(i, j));
        if (it == totals.end())
            continue;
        if (row.size() != n - 1)
            throw std::logic_error("incorrect Kubo series order");
        if (std::all_of(row.begin(), row.end(), [](Complex z) { return z == Complex{}; }))
            continue;
        row.insert(row.begin(), Complex{});
        if (i <= j)
            for (std::size_t t = 1; t < n; ++t)
                it->second.c[t] += checked_real(row[t], "thermal Kubo response");
        auto item = encode_moment_row(row);
        item["a"] = k.a;
        item["b"] = k.b;
        item["delta"] = k.displacement;
        data["covariance"].push_back(std::move(item));
    }
    for (auto &[pair, series] : totals) {
        auto [i, j] = pair;
        auto key = susceptibility_key(i, j);
        out["series"][key + "_per_cell"] = encode_series(series, "beta", "per translation cell");
        if (spins)
            out["series"][key + "_per_site"] =
                encode_series((Real(1) / *spins) * series, "beta", "per physical spin");
        thermal.at("selected_susceptibilities").push_back({i, j, key});
    }
}
template <class Probe, class ModelType, class Parse>
void quantum_spatial_response(json &out, const json &input, const ModelType &m, std::size_t n,
                              const Limits &limits, std::optional<int> spins, Parse parse,
                              Progress progress) {
    spatial_response(out, input, n, spins, [&](const auto &probes, std::size_t order) {
        StaticRequest<Probe> request;
        request.limits = limits;
        // The products solver divides the aggregate cap across workers.
        request.workspace_bytes = limits.thermal_products ? limits.max_dense_workspace_bytes
                                                         : limits.dense_bytes_per_worker();
        for (auto &q : probes)
            request.correlations.push_back(parse(q));
        return thermal_kubo(m, order, request, progress);
    });
}

inline constexpr auto qfi_key = "quantum_fisher_information";
inline constexpr auto qfi_convention =
    "SLD Fisher matrix for unitary generators, cosine plus sine, beta";
template <class Parse> void fisher_request(const json &input, Parse collect) {
    if (!input.contains(qfi_key))
        return;
    const auto &spec = input.at(qfi_key);
    if (!spec.is_object() || spec.size() != 1 || !spec.contains("probes") ||
        !spec.at("probes").is_array() || spec.at("probes").empty())
        throw std::invalid_argument("quantum_fisher_information requires a nonempty probes array");
    std::set<std::string> names;
    for (const auto &op : spec.at("probes")) {
        if (!op.is_object() || !op.contains("name") || !op.at("name").is_string() ||
            op.at("name") == "" || !names.insert(op.at("name").get<std::string>()).second)
            throw std::invalid_argument("quantum Fisher probes need unique names");
        collect(op);
    }
}

inline void encode_fisher(json &out, const StaticResult &r) {
    auto &data = out[qfi_key];
    data = {{"channels", r.channels},
            {"convention", qfi_convention},
            {"components", json::array()},
            {"covariance", json::array()},
            {"finite_solves", r.clusters},
            {"graph_hits", r.graph_hits},
            {"worker_threads", r.workers},
            {"max_states", r.max_states},
            {"largest_dense_workspace_estimate", r.max_workspace}};
    for (auto &v : r.components)
        data["components"].push_back({{"channel", v.channel},
                                      {"id", v.id},
                                      {"position", {v.position[0], v.position[1], v.position[2]}}});
    for (auto &[key, row] : r.covariance) {
        if (std::all_of(row.begin(), row.end(), [](Complex z) { return z == Complex{}; }))
            continue;
        auto item = encode_moment_row(row);
        item["a"] = key.a;
        item["b"] = key.b;
        item["delta"] = key.displacement;
        data["covariance"].push_back(std::move(item));
    }
}

template <class Parse>
std::set<int> frequency_request(const json &input, std::size_t n, Parse collect) {
    constexpr auto key = "thermal_frequency_moments";
    if (!input.contains(key))
        return {};
    const auto &s = input.at(key);
    if (!s.is_object() || s.size() != 2 || !s.contains("probes") || !s.contains("powers") ||
        !s.at("probes").is_array() || s.at("probes").empty() || !s.at("powers").is_array() ||
        s.at("powers").empty())
        throw std::invalid_argument("thermal frequency moments require probes and powers");
    std::set<int> powers;
    for (auto &k : s.at("powers"))
        if (!k.is_number_integer() || k < 0 || k > 32 || n + k.get<int>() > 32 ||
            !powers.insert(k.get<int>()).second)
            throw std::invalid_argument(
                "expected distinct nonnegative frequency powers with thermal order + power <= 32");
    std::set<std::string> names;
    for (auto &op : s.at("probes")) {
        if (!op.is_object() || !op.contains("name") || !op.at("name").is_string() ||
            op.at("name") == "" || !names.insert(op.at("name").get<std::string>()).second)
            throw std::invalid_argument("thermal frequency moments need unique named probes");
        collect(op);
    }
    return powers;
}

template <class Solve>
void encode_thermal_moments(json &out, const std::set<int> &powers, Solve solve) {
    if (powers.empty())
        return;
    auto &data = out["thermal_frequency_moments"];
    data = {{"components", json::array()},
            {"means", json::array()},
            {"convention", "connected <A(0)^dagger ad_H^k B(R)> in beta, raw frequency powers"}};
    for (int power : powers) {
        auto result = solve(power);
        if (power == *powers.begin()) {
            data["channels"] = result.channels;
            for (auto &v : result.components)
                data["components"].push_back(
                    {{"channel", v.channel},
                     {"id", v.id},
                     {"position", {v.position[0], v.position[1], v.position[2]}}});
            for (auto &mean : result.means)
                data["means"].push_back(encode_moment_row(mean));
        }
        auto id = std::to_string(power);
        data["calculations"][id] = {{"finite_solves", result.clusters},
                                    {"graph_hits", result.graph_hits},
                                    {"max_states", result.max_states},
                                    {"largest_dense_workspace_estimate", result.max_workspace},
                                    {"worker_threads", result.workers},
                                    {"enumeration", encode_enumeration(result.enumeration)}};
        if (result.method == "local_product_graph")
            data["calculations"][id]["kernel"] = result.method;
        auto &rows = data["moments"][id];
        rows = json::array();
        for (auto &[k, row] : result.covariance) {
            if (std::all_of(row.begin(), row.end(), [](Complex z) { return z == Complex{}; }))
                continue;
            auto item = encode_moment_row(row);
            item["a"] = k.a;
            item["b"] = k.b;
            item["delta"] = k.displacement;
            rows.push_back(std::move(item));
        }
    }
}
template <class Probe, class ModelType, class Parse>
void run_thermal_moments(json &out, const json &input, const ModelType &m, std::size_t n,
                         const Limits &limits, Parse parse, Progress progress) {
    StaticRequest<Probe> req;
    req.limits = limits;
    req.workspace_bytes = limits.thermal_products ? limits.max_dense_workspace_bytes
                                                  : limits.dense_bytes_per_worker();
    if (input.contains(qfi_key)) {
        fisher_request(input, [&](const json &op) { req.correlations.push_back(parse(op)); });
        encode_fisher(out, thermal_qfi(m, n, req, progress));
        req.correlations.clear();
    }
    auto powers =
        frequency_request(input, n, [&](const json &op) { req.correlations.push_back(parse(op)); });
    encode_thermal_moments(out, powers,
                           [&](int k) { return thermal_frequency_moment(m, n, k, req, progress); });
}
} // namespace glc
