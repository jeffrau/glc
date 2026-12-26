#pragma once
#include "glc/json_api.hpp"
#include "glc/frequency_moments.hpp"
namespace glc {
Json strong_coupling_json(const Json &, int, Progress, const char *);
Json encode_pairs(const PairResult &);
bool is_local_model(const Json &);
FrequencyResult local_frequency_moments(const Json &, int, std::size_t, Progress);
Model local_geometry(const Json &);
Json run_local_json(const Json &, int, Progress, const std::string &,
                              bool inspect = false, bool covariance_only = false,
                              bool coupled = false, bool inspect_internal = false);
} // namespace glc
