#pragma once
#include "glc/pairs.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
namespace glc {
// Shared CLI/Python schema. The callback receives support size and class/state count.
nlohmann::json run_json(const nlohmann::json &, int override_order = -1, Progress = {});
// Additional equal-time pass on a thermal input, without repeating log Z and Kubo.
nlohmann::json thermal_covariance_json(const nlohmann::json &);
nlohmann::json coupled_json(nlohmann::json input, Progress = {});
nlohmann::json coupled_spectrum_json(const nlohmann::json &, const nlohmann::json &, Real lambda,
                                     PairSpectrumOptions);
bool has_exact() noexcept;
// File input preserves physical number literals. Overrides are applied before dispatch.
nlohmann::json run_json_text(std::string_view,
                             const nlohmann::json &overrides = nlohmann::json::object(),
                             Progress = {}, int override_order = -1);
nlohmann::json symmetry_json(const nlohmann::json &);
nlohmann::json internal_symmetry_json(const nlohmann::json &);
// Evaluate saved hopping and response amplitudes without repeating the expansion.
nlohmann::json band_branches_json(const nlohmann::json &result, const nlohmann::json &momenta,
                                  const nlohmann::json &direction=nullptr, int order=-1);
nlohmann::json spectrum_json(const nlohmann::json &result, const nlohmann::json &momenta,
                             Real lambda, int truncate_order = -1);
nlohmann::json pair_spectrum_json(const nlohmann::json &result, const nlohmann::json &momenta,
                                  Real lambda, PairSpectrumOptions options);
nlohmann::json pair_weight_series_json(const nlohmann::json &result, const nlohmann::json &momenta);
nlohmann::json pair_bound_series_json(const nlohmann::json &result, const nlohmann::json &momenta,
                                      PairSeriesOptions options);
// Near-diagonal integrated differential approximants, including rejected fits.
nlohmann::json ida_table_json(const Series &, Real at, int degree, const std::string &name);
} // namespace glc
