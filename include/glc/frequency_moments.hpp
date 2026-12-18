#pragma once
#include "glc/static_response.hpp"

namespace glc {
// Infinite-temperature moments of the ordered spectrum. Index k is the
// frequency power, including odd powers, without a factorial. L(B)=[H,B].
struct FrequencyResult {
    std::vector<std::string> channels;
    std::vector<StaticComponent> components;
    std::vector<Complex> means;
    // <A(0)^dagger L^k B(R)>_infinity, with the mean product removed at k=0.
    std::map<HoppingKey, std::vector<Complex>> connected;
    std::vector<std::size_t> strings, translated_strings;
    std::size_t peak_workspace_bytes = 0;
    std::optional<int> physical_spins;
};

FrequencyResult frequency_moments(const Model &, std::size_t order, const std::vector<Observable> &,
                                  std::size_t workspace_bytes = Limits::default_workspace_bytes,
                                  Progress = {});
// Compile with thermal=true so the Hamiltonian includes the full onsite terms.
FrequencyResult frequency_moments(const CompiledModel &, std::size_t order,
                                  const std::vector<LocalProbe> &,
                                  std::size_t workspace_bytes = Limits::default_workspace_bytes,
                                  Progress = {});
} // namespace glc
