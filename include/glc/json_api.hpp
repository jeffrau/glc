#pragma once
#include "glc/pairs.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
namespace glc {
#ifdef GLC_QUAD
using Json = nlohmann::basic_json<std::map, std::vector, std::string, bool, std::int64_t,
                                  std::uint64_t, Real>;
#else
using Json = nlohmann::json;
#endif
// Shared CLI/Python schema. The callback receives support size and class/state count.
Json run_json(const Json &, int override_order = -1, Progress = {});
// Additional equal-time pass on a thermal input, without repeating log Z and Kubo.
Json thermal_covariance_json(const Json &);
Json coupled_json(Json input, Progress = {});
Json coupled_spectrum_json(const Json &, const Json &, Real lambda, PairSpectrumOptions);
bool has_exact() noexcept;
#ifndef GLC_QUAD
bool has_quad() noexcept;
// Unlike the DOM-returning functions, retain all digits on output as well.
std::string run_json_string(std::string_view, const Json &overrides = Json::object(), Progress = {},
                            int override_order = -1, int indent = -1);
// All digits of a quad result cross the C++ API as JSON number tokens.
// Pass the returned text back to evaluate saved spectra without rounding.
std::string quad_json(std::string_view operation, std::string_view input,
                      std::string_view options = "{}", Progress progress = {});
#endif
// File input preserves physical number literals. Overrides are applied before dispatch.
Json run_json_text(std::string_view, const Json &overrides = Json::object(), Progress = {},
                   int override_order = -1);
Json symmetry_json(const Json &);
Json internal_symmetry_json(const Json &);
// Evaluate saved hopping and response amplitudes without repeating the expansion.
Json band_branches_json(const Json &result, const Json &momenta, const Json &direction = nullptr,
                        int order = -1);
Json spectrum_json(const Json &result, const Json &momenta, Real lambda, int truncate_order = -1);
Json pair_spectrum_json(const Json &result, const Json &momenta, Real lambda,
                        PairSpectrumOptions options);
Json pair_weight_series_json(const Json &result, const Json &momenta);
Json pair_bound_series_json(const Json &result, const Json &momenta, PairSeriesOptions options);
// Near-diagonal integrated differential approximants, including rejected fits.
Json ida_table_json(const Series &, Real at, int degree, const std::string &name);
} // namespace glc
