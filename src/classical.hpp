#pragma once
#include "glc/json_api.hpp"
namespace glc {
Json classical_json(const Json &, int, Progress, bool inspect = false,
                              bool covariance_only = false);
}
#ifdef GLC_WITH_EXACT
#include <gmpxx.h>
namespace glc::exact {
mpq_class rational_token(Json, const std::string &);
}
#endif
