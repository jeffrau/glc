#pragma once
#include "glc/static_response.hpp"
#include "json_values.hpp"
#include <set>

namespace glc {
inline json encode_moment_row(const std::vector<Complex> &row) {
    json values = json::array(), tails = json::array();
    bool extra = false;
    for (auto z : row) {
        if (!std::isfinite(double(z.real())) || !std::isfinite(double(z.imag())))
            throw std::overflow_error("frequency moment outside JSON number range");
        values.push_back(complex_number(z));
        // Keep low parts separate until spatial sums are complete.
        Complex tail = z - Complex(double(z.real()), double(z.imag()));
        extra |= tail != Complex{};
        tails.push_back(complex_number(tail));
    }
    json data = {{"coefficients", std::move(values)}};
    if (extra)
        data["residuals"] = std::move(tails);
    return data;
}

template <class Probe, class ModelType, class Parse>
void run_thermal_moments(json &out, const json &input, const ModelType &m, std::size_t n,
                         const Limits &limits, Parse parse, Progress progress) {
    constexpr auto key = "thermal_frequency_moments";
    if (!input.contains(key))
        return;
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
    StaticRequest<Probe> req;
    req.limits = limits;
    req.workspace_bytes = limits.dense_bytes_per_worker();
    std::set<std::string> names;
    for (auto &op : s.at("probes")) {
        if (!op.is_object() || !op.contains("name") || !op.at("name").is_string() ||
            op.at("name") == "" || !names.insert(op.at("name").get<std::string>()).second)
            throw std::invalid_argument("thermal frequency moments need unique named probes");
        req.correlations.push_back(parse(op));
    }
    auto &data = out[key];
    data = {{"components", json::array()},
            {"means", json::array()},
            {"convention", "connected <A(0)^dagger ad_H^k B(R)> in beta, raw frequency powers"}};
    for (int power : powers) {
        auto result = thermal_frequency_moment(m, n, power, req, progress);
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
} // namespace glc
