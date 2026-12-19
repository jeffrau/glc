#pragma once
#include "glc/json_api.hpp"
#include "glc/nlce.hpp"
namespace glc {
OperatorModel nlce_model(const Json &, int);
LocalProbe nlce_probe(const Json &, const OperatorModel &, Real);
LocalProbe nlce_bond_probe(const Json &, const Json &);
Json nlce_json(const Json &, int, Progress, const char *);
} // namespace glc
