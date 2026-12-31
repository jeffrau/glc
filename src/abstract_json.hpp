#pragma once
#include "abstract_thermal.hpp"
#include "glc/json_api.hpp"

namespace glc {
void combine_graph_work(abstract_ht::Summary &, const abstract_ht::Summary &);
void graph_stats(Json &, const abstract_ht::Summary &);
bool integer_thermal_request(const Json &, const Model &, int, const Limits *automatic = nullptr);
void abstract_json(Json &, const Json &, const Model &, int, Limits, Progress);
} // namespace glc
