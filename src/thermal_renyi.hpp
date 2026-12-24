#pragma once
#include "glc/json_api.hpp"

namespace glc::experimental {
Json thermal_renyi_json(const Json &, int, Progress, const Model &);
}
