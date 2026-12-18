#pragma once
#include "glc/json_api.hpp"
#include "glc/frequency_moments.hpp"
namespace glc {
nlohmann::json encode_pairs(const PairResult &);
bool is_local_model(const nlohmann::json &);
FrequencyResult local_frequency_moments(const nlohmann::json &, int, std::size_t, Progress);
Model local_geometry(const nlohmann::json &);
nlohmann::json run_local_json(const nlohmann::json &, int, Progress, const std::string &,
                              bool inspect = false, bool covariance_only = false,
                              bool coupled = false, bool inspect_internal = false);
} // namespace glc
