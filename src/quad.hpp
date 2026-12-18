#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <string_view>

// Text is the ABI between the two compilations. No binary128, Eigen,
// nlohmann JSON or Python types cross this boundary.
namespace glc_quad {
using Callback = std::function<void(std::size_t, std::size_t)>;
std::string execute(std::string_view operation, std::string_view text,
                    std::string_view options = "{}", Callback progress = {});
} // namespace glc_quad
