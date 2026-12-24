#pragma once
#include "glc/static_response.hpp"

namespace glc::local_detail {
struct InverseResult {
    Series energy, gap;
    StaticResult response;
    std::size_t supports = 0, topologies = 0, support_bytes = 0;
};
InverseResult inverse_response(const CompiledModel &, int order, const StaticRequest<LocalProbe> &,
                               bool gap, Progress);
} // namespace glc::local_detail
