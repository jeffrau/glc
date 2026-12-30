#pragma once
#include "glc/json_api.hpp"
#include <algorithm>
#include <cmath>
namespace glc {
inline void override_site_field(Atom &a, const Vec3 &field, const Vec3 &uniform, Real mu) {
    Vec3 h = mu * a.g.transpose() * (field - uniform);
    if (!a.onsite.size())
        a.onsite = Matrix::Zero(a.twice_spin + 1, a.twice_spin + 1);
    auto axes = spin_matrices(a.twice_spin);
    for (int k = 0; k < 3; ++k)
        a.onsite -= h[k] * axes[k];
}
using json = Json;
inline std::optional<std::size_t> cluster_limit_from_json(const Json &limits) {
    auto it = limits.find("max_clusters");
    if (it == limits.end() || it->is_null())
        return std::nullopt;
    if (!it->is_number_integer() || (!it->is_number_unsigned() && it->get<std::int64_t>() < 0) ||
        !it->get<std::uint64_t>() ||
        it->get<std::uint64_t>() > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("max_clusters must be a positive integer or null");
    return it->get<std::size_t>();
}
inline json encode_enumeration(const EnumerationStats &s) {
    json out = {{"worker_threads", s.workers},
                {"candidate_extensions", s.candidates},
                {"accepted_extensions", s.accepted},
                {"deferred_onsite_sources", s.deferred_sources}};
    if (s.inventory_peak_bytes)
        out["inventory_peak_bytes"] = s.inventory_peak_bytes;
    return out;
}
inline Vec3 vec(const json &j) {
    if (!j.is_array() || j.empty() || j.size() > 3)
        throw std::invalid_argument("vector must have 1..3 entries");
    Vec3 x = Vec3::Zero();
    for (std::size_t i = 0; i < j.size(); ++i)
        x[i] = j[i].get<Real>();
    return x;
}
inline void check_spin_probe_keys(const json &q) {
    for (const auto &[key, value] : q.items())
        if (key != "name" && key != "kind" && key != "direction" && key != "weights")
            throw std::invalid_argument("unknown " + q.value("kind", "spin") +
                                        " observable key: " + key);
}

struct SpinProbe {
    Vec3 direction = Vec3::UnitZ();
    std::vector<Real> weights;
};

inline SpinProbe parse_spin_probe(const json &q, std::size_t count) {
    check_spin_probe_keys(q);
    auto finite_real = [](const json &v) {
        return v.is_number() && std::isfinite(v.get<Real>());
    };
    SpinProbe probe;
    if (q.contains("direction")) {
        const auto &d = q.at("direction");
        if (!d.is_array() || d.empty() || d.size() > 3 ||
            !std::all_of(d.begin(), d.end(), finite_real))
            throw std::invalid_argument("direction needs one vector of 1..3 finite real numbers");
        probe.direction = vec(d);
    }
    if (q.contains("weights")) {
        const auto &w = q.at("weights");
        if (!w.is_array() || (!w.empty() && w.size() != count) ||
            !std::all_of(w.begin(), w.end(), finite_real))
            throw std::invalid_argument("weights need one finite real scalar per physical spin");
        probe.weights = w.get<std::vector<Real>>();
    }
    return probe;
}

inline Tensor tensor(const json &j) {
    if (j.size() != 3)
        throw std::invalid_argument("tensor must be 3 by 3");
    Tensor t;
    for (int i = 0; i < 3; ++i) {
        if (j[i].size() != 3)
            throw std::invalid_argument("tensor must be 3 by 3");
        for (int k = 0; k < 3; ++k)
            t(i, k) = j[i][k].get<Real>();
    }
    return t;
}
inline Matrix matrix(const json &j, int d) {
    if (int(j.size()) != d)
        throw std::invalid_argument("onsite matrix dimension mismatch");
    Matrix m(d, d);
    for (int i = 0; i < d; ++i) {
        if (int(j[i].size()) != d)
            throw std::invalid_argument("onsite matrix dimension mismatch");
        for (int k = 0; k < d; ++k) {
            const auto &v = j[i][k];
            if (v.is_array()) {
                if (v.size() != 2)
                    throw std::invalid_argument("complex entry must be [real, imaginary]");
                m(i, k) = {v[0].get<Real>(), v[1].get<Real>()};
            } else
                m(i, k) = v.get<Real>();
        }
    }
    return m;
}
inline json encode_series(const Series &s, std::string variable, std::string normalization) {
    return {{"variable", variable},
            {"normalization", normalization},
            {"known_order", s.order()},
            {"coefficients", s.c}};
}
inline json complex_number(Complex z) {
    return json::array({z.real(), z.imag()});
}
inline json encode_matrix(const Matrix &matrix) {
    json rows = json::array();
    for (int i = 0; i < matrix.rows(); ++i) {
        json row = json::array();
        for (int j = 0; j < matrix.cols(); ++j)
            row.push_back(complex_number(matrix(i, j)));
        rows.push_back(row);
    }
    return rows;
}
inline json encode_matrices(const std::vector<Matrix> &series) {
    json output = json::array();
    for (const auto &a : series)
        output.push_back(encode_matrix(a));
    return output;
}

} // namespace glc
