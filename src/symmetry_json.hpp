#pragma once
#include "json_values.hpp"
namespace glc {
bool extended_symmetry(const json &);
void check_symmetry_keys(const json &settings);
void parse_symmetry(const json &, Limits &, json &, bool inspect = false);
void symmetry_output(json &, const json &, const Limits &);
json inspection(const json &);
} // namespace glc
