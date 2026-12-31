#pragma once
#include "glc/cache.hpp"
#include "glc/clusters.hpp"
#include "glc/symmetry.hpp"
namespace glc {
// Zero-based unordered source indices. Omission means every pair, an
// engaged empty vector asks for first derivatives alone.
using ThermalPairs = std::optional<std::vector<std::pair<std::size_t, std::size_t>>>;
struct ThermalResult {
    bool sparse_weights = false;
    std::size_t stored_cluster_weights = 0, omitted_zero_weights = 0;
    std::size_t pendant_cycle_embeddings = 0, bicyclic_embeddings = 0;
    std::size_t bridge_response_kernels = 0;
    std::size_t spin_flip_reused_embeddings = 0, spin_flip_split_embeddings = 0,
                largest_thermal_block = 0;
    int worker_threads = 1;
    std::size_t worker_batches = 0, largest_worker_batch = 0, batched_kernels = 0,
                cluster_batch_limit = 0;
    std::size_t analytic_prefix_embeddings = 0;
    Real analytic_prefix_residual = 0, analytic_prefix_relative_residual = 0;
    Real forbidden_weight_residual = 0, forbidden_weight_relative_residual = 0;
    Series log_partition, energy, heat_capacity, entropy, expectation, susceptibility;
    std::size_t clusters = 0, clusters_pruned = 0, cluster_orbits = 0;
    CacheStats cache;
    SymmetryStats symmetry;
    bool has_observable = false;
    // Named thermal sources in request order. All entries are per translation cell.
    std::size_t finite_traces = 0, largest_cluster_states = 0, max_components = 0;
    std::size_t product_multisets = 0, product_orderings = 0;
    std::size_t peak_dense_workspace = 0, batch_dense_workspace_bound = 0;
    std::vector<std::string> names;
    // For single-field orders above two, entry k-1 is d^k log Z/ds^k per cell.
    std::vector<Series> field_derivatives;
    std::vector<Series> expectations;
    std::vector<std::vector<Series>> susceptibilities;
    // Selected requests leave the dense matrix empty.
    std::map<std::pair<std::size_t, std::size_t>, Series> selected_susceptibilities;
    EnumerationStats enumeration;
    double enumeration_seconds = 0;
    // Opt-in thermal timings. Work sums elapsed intervals across workers.
    std::map<std::string, double> phase_seconds, work_seconds;
};
// H(s) = H - sum_i s_i Q_i. The matrix is d<Q_i>/ds_j at s = 0.
ThermalResult thermal_response(const Model &, const std::vector<Observable> &, std::size_t order,
                               Limits = {}, Progress = {}, std::size_t field_order = 2,
                               ThermalPairs = {});
ThermalResult high_temperature(const Model &, const Observable &, std::size_t order, Limits = {},
                               Progress = {}, std::size_t field_order = 2);
struct ExcitationSpace {
    // One list per sublattice; levels refer to the prepared local reference basis.
    // Empty outer list selects level 1 on every site. Empty inner lists omit a site.
    std::vector<std::vector<int>> levels;
};
struct ExcitationFlavor {
    int basis = 0, level = 1;
};
ExcitationSpace resolve_excitation_space(const Model &, const ExcitationSpace & = {});
ExcitationSpace all_local_excitations(const Model &);
std::vector<ExcitationFlavor> excitation_flavors(const Model &, const ExcitationSpace & = {});
struct HoppingKey {
    int a = 0, b = 0;
    Cell displacement{};
    auto operator<=>(const HoppingKey &) const = default;
};
struct TransitionSeries {
    std::string name;
    // Row: retained excitation; column: probe component; delta = root cell - row cell.
    std::map<HoppingKey, std::vector<Complex>> amplitudes;
    // Fractional probe centers; empty preserves the original onsite-site indexing.
    std::vector<Vec3> positions;
};
// All one-particle weights in a linked sum must use the same basis convention.
enum class HoppingMethod { none, projective, parity_bloch, unitary };
struct GroundResult {
    std::size_t abstract_embeddings = 0, abstract_subtractions = 0;
    int normalization_sites=0; // 0 retains the one-spin-per-vertex convention.
    Series energy, expectation;
    std::map<std::string, double> phase_seconds;
    std::size_t largest_cluster_states = 0, largest_wavefunction_entries = 0;
    bool rectangle_order_cone = false;
    std::size_t certified_reference_clusters = 0, full_reference_screens = 0;
    std::size_t corner_reference_clusters = 0;
    Real forbidden_weight_residual = 0;
    int worker_threads = 1;
    std::size_t worker_batches = 0, largest_worker_batch = 0, batched_kernels = 0,
                cluster_batch_limit = 0;
    std::map<HoppingKey, std::vector<Complex>> hopping;
    // Hopping indices label these flavors; empty retains legacy level-1 site indexing.
    std::vector<ExcitationFlavor> flavors;
    CacheStats excitation_graphs, rooted_graphs, pair_graphs;
    bool rooted_excitations = false;
    bool high_field_graphs = false;
    bool observable_from_reference_energy = false;
    Real reference_observable_factor = 0;
    std::vector<TransitionSeries> transitions;
    std::size_t response_clusters = 0; // placements, including distinct probe roots
    std::size_t response_solves = 0, response_shared_with_pairs = 0;
    std::size_t shared_pair_cache_hits = 0; // joint batches restored without a solve
    std::size_t cluster_orbits = 0, cluster_orbits_pruned = 0;
    bool site_pair_creation_bound = false;
    std::size_t deletion_maps = 0, composed_parents = 0, compact_operators = 0;
    std::size_t packed_sectors = 0, omitted_sectors = 0, metric_orders_saved = 0;
    std::size_t tiled_sectors = 0, gathered_sectors = 0;
    std::size_t indexed_operators = 0, reused_components = 0;
    std::size_t parallel_placements = 0, parallel_parents = 0;
    bool used_sites = false;
    bool compact_site_ground = false; // Ground-state basis used in the induced-site solve.
    std::vector<int> indexed_levels;
    bool site_independent_set_bound = false;
    bool site_onsite_bound = false;
    std::size_t site_support_limit = 0;
    std::size_t clusters = 0, clusters_pruned = 0;
    CacheStats cache;
    SymmetryStats symmetry;
    bool has_observable = false;
    EnumerationStats enumeration;
    // Symmetry images retaining a representative's excitation matrices for subtraction.
    std::size_t shared_response_weights = 0;
    HoppingMethod hopping_method = HoppingMethod::none;
};
GroundResult zero_temperature(const Model &, const Observable &, const Reference &,
                              std::size_t order, Limits = {}, bool excitations = false,
                              Progress = {}, const std::vector<Observable> &probes = {},
                              const ExcitationSpace & = {});
GroundResult ising_rectangles(const Model &, const Observable &, const Reference &,
                              std::size_t order, Limits = {}, Progress = {});
std::vector<Real> excitation_bands(const Model &, const GroundResult &, Vec3 reciprocal_momentum,
                                   Real lambda);
struct OneParticleSpectrum {
    std::vector<Real> energies;
    // Per-spin weights: (p,q) = conjugate(amplitude_p) * amplitude_q.
    std::vector<Matrix> band_tensors;
    std::vector<Matrix> total_tensor_series;
};
OneParticleSpectrum one_particle_spectrum(const Model &, const GroundResult &,
                                          Vec3 reciprocal_momentum, Real lambda);
} // namespace glc
