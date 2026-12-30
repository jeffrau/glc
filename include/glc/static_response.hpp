#pragma once
#include "glc/local_clusters.hpp"

namespace glc {
// H = H0 + lambda V + h lambda^a A + h^2 lambda^b B / 2.
// Each derivative is a sum of translated Hermitian operators.
template <class Probe> struct StaticRequest {
    std::optional<Probe> A, B;
    int a_power = 0, b_power = 0;
    // Modulate A at its first endpoint by (-1)^(parity . cell).
    Cell parity{};
    std::optional<Vec3> wavevector; // cell Fourier mode for abstract graphs
    std::vector<Probe> correlations;
    Limits limits;
    std::size_t workspace_bytes = Limits::default_workspace_bytes;
    // Select the curvature calculation within the chosen expansion.
    std::string method = "auto";
};
struct StaticComponent {
    int channel;
    std::string id;
    Vec3 position;
};
struct StaticResult {
    std::size_t abstract_embeddings = 0, abstract_subtractions = 0;
    Series derivative, second_derivative;
    std::vector<StaticComponent> components;
    std::vector<std::string> channels;
    std::vector<std::vector<Complex>> means; // One series per physical component.
    std::map<HoppingKey, std::vector<Complex>> covariance;
    int periodic_dimensions = 3;
    // Ordered <Q_a(0)^dagger Q_b(delta)>, without a per-cell divisor.
    std::vector<Complex> correlation(int a, int b, Cell delta = {}) const;
    std::size_t clusters = 0, graph_hits = 0, max_states = 0, compact_solves = 0, max_workspace = 0;
    std::size_t rejected_extensions = 0, removed_source_rows = 0;
    std::size_t pruned_bridges = 0;
    // Thermal ordered insertions. Batch hits are included in graph_hits.
    std::size_t placements = 0, batch_hits = 0, symmetry_hits = 0;
    int workers = 1;
    EnumerationStats enumeration;
    // Cell totals. Normalize the tensor by the requested number of physical spins.
    std::vector<Matrix> tensor(Vec3 momentum) const;
    std::string method = "direct";
    bool used_sites = false; // ordinary induced-site pass, independent of hopping
};
StaticResult static_response(const Model &, const Reference &, std::size_t,
                             const StaticRequest<Observable> &, Progress = {});
StaticResult static_response(const CompiledModel &, std::size_t, const StaticRequest<LocalProbe> &,
                             Progress = {});
// Equal-time ordered covariances and component means, through beta^order.
// The compiled model must include h0 in the thermal interaction inventory.
StaticResult thermal_covariance(const Model &, std::size_t, const StaticRequest<Observable> &,
                                Progress = {});
StaticResult thermal_covariance(const CompiledModel &, std::size_t, const StaticRequest<LocalProbe> &,
                                Progress = {});
// Connected imaginary-time average chi/beta through beta^order. Add one
// power of beta for susceptibility. The covariance rows are cell totals.
StaticResult thermal_kubo(const Model &, std::size_t order, const StaticRequest<Observable> &,
                          Progress = {});
StaticResult thermal_kubo(const CompiledModel &, std::size_t order,
                          const StaticRequest<LocalProbe> &, Progress = {});
// SLD Fisher matrix of translated Hermitian generators through beta^order.
StaticResult thermal_qfi(const Model &, std::size_t order, const StaticRequest<Observable> &,
                         Progress = {});
StaticResult thermal_qfi(const CompiledModel &, std::size_t order,
                         const StaticRequest<LocalProbe> &, Progress = {});
// Ordered thermal <A^dagger ad_H^power B>. At power zero return the
// connected covariance. Positive powers have no disconnected part or means.
StaticResult thermal_frequency_moment(const Model &, std::size_t order, std::size_t power,
                                      const StaticRequest<Observable> &, Progress = {});
StaticResult thermal_frequency_moment(const CompiledModel &, std::size_t order, std::size_t power,
                                      const StaticRequest<LocalProbe> &, Progress = {});
} // namespace glc
