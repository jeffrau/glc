#pragma once
#include "glc/model.hpp"
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <set>

namespace glc {
struct Instance {
    int term = 0;
    Cell origin{};
    auto operator<=>(const Instance &) const = default;
};
using Cluster = std::vector<Instance>;
struct Canonical {
    Cluster terms;
    Cell shift;
};
Canonical canonicalize(const Prepared &, Cluster);
std::vector<Site> cluster_sites(const Prepared &, const Cluster &);
struct SymmetryRequest;
struct Limits {
    // A basis count is distinct from the cost of a dense block.
    std::optional<std::size_t> max_states;
    // An optional work limit, independent of inventory memory. The
    // effective count is for comparisons only, never an allocation size.
    std::optional<std::size_t> max_clusters;
    std::size_t cluster_limit() const {
        return max_clusters.value_or(std::numeric_limits<std::size_t>::max());
    }
    std::size_t kernel_cache_bytes = 64 * 1024 * 1024;
    bool selection_rules = true;
    bool sector_blocks = true;
    bool thermal_graphs = true;
    bool high_field_graphs = true;
    // Grow high-field interaction supports up to verified spatial symmetries.
    bool high_field_orbits = true;
    bool reference_observable_identity = true;
    bool thermal_orbits = true;
    bool thermal_scalar_sources = true;
    bool thermal_real_arithmetic = true;
    bool thermal_half_powers = true;
    bool thermal_spin_flip = true;
    bool thermal_path_weights = true;
    bool thermal_pendant_cycle_weights = true;
    bool thermal_bicyclic_weights = true;
    bool thermal_next_cycle_weights = true;
    bool thermal_next_path_weights = true;
    bool thermal_exact_zeros = true;
    bool thermal_order_bound_zeros = true;
    bool thermal_known_prefixes = true;
    bool thermal_compensated_sums = true;
    bool thermal_sparse_weights = true;
    bool thermal_leaf_components = true;
    bool parity_bloch = true;
    bool projective_bloch = true;
    bool site_clusters = false;
    bool abstract_graphs = false;
    // Evaluate connected local products on thermal site graphs (onsite sources only).
    bool thermal_products = false;
    // Prefer induced sites for ordinary Ising energy, means, level-one
    // hopping and eligible static passes. To force interactions, set both
    // automatic_ising_sites and site_clusters to false.
    bool automatic_ising_sites = true;
    // Energy only, with explicit Reference::fields. Ordinary high field
    // continues to use interaction clusters.
    bool automatic_reference_field_sites = true;
    bool automatic_site_levels = true;
    bool site_graphs = true;
    bool induced_optimizations = true; // diagnostic switch for the reference traversal
    bool compact_states = true;
    bool rectangle_real_arithmetic = true;
    bool rectangle_order_cone = true;
    bool reference_certificate = true;
    bool site_orbits = true;
    bool site_charge_pruning = true;
    bool site_independent_set_pruning = true;
    int threads = 1;
    std::size_t worker_batch_size = 0; // zero selects a bounded automatic cluster batch
    bool use_symmetry = false;
    Real symmetry_geometry_tolerance = 1e-6L, symmetry_tensor_tolerance = 1e-12L;
    std::shared_ptr<const SymmetryRequest> symmetry;
    // Reject a site solve instead of falling back to an exhaustive H0 screen.
    bool require_site_certificate = false;
    // Use the finite-order level bound before forming product-state indices.
    bool site_level_bound = false;
    // Share only translated copies of the same Hamiltonian and site support.
    bool reuse_response = true;
    // Zero bounds parallel batches automatically and allows large singleton jobs.
    std::size_t max_pair_workspace_bytes = 0;
    // Topological equivalence of finite spin excitations and probe insertions.
    bool excitation_graphs = true;
    // Tighten compact pair frames using the two ends of a probe contraction.
    bool pair_probe_pruning = true;
    // Exact endpoint pruning and orbit reduction in abstract pair graphs.
    bool pair_reduction = true;
    // Reuse certified zero corrections and equivalent Ising exterior problems.
    bool ising_boundary_reuse = true;
    bool parallel_enumeration = true;
    bool thermal_defer_sources = true;
    bool thermal_profile = false;
    bool thermal_parallel_prepare = true;
    bool thermal_connected_subsets = true;
    // Aggregate spin thermal / unitary workspace estimate. The JSON option
    // max_local_workspace_bytes also controls local and static requests.
    // Saturate on narrow targets instead of wrapping the default to zero.
    static constexpr std::size_t default_workspace_bytes =
        std::min<unsigned long long>(8ULL << 30, std::numeric_limits<std::size_t>::max());
    std::size_t max_dense_workspace_bytes = default_workspace_bytes;
    // State discovery, direct indices and sparse assembly have distinct
    // lifetimes and costs from dense powers and wave histories.
    std::size_t max_support_workspace_bytes = default_workspace_bytes;
    // Factor two-source responses across singly used exchange bridges.
    bool thermal_bridge_responses = true;
    std::size_t support_bytes_per_worker() const {
        return max_support_workspace_bytes / std::size_t(std::max(1, threads));
    }
    std::size_t dense_bytes_per_worker() const {
        return max_dense_workspace_bytes / std::size_t(std::max(1, threads));
    }
};
// Include n=2 even at low order for the full-space one-particle certificate.
inline int site_level_cap(int twice_spin, std::size_t order, bool excitations) {
    const auto reachable = order / 2 + std::size_t(excitations);
    return int(std::min<std::size_t>(twice_spin,
                                     std::max<std::size_t>(excitations ? 2 : 1, reachable)));
}
using Progress = std::function<void(std::size_t, std::size_t)>;
using ClusterFilter = std::function<bool(const Cluster &)>;
struct SymmetryInfo;
struct EnumerationStats {
    std::size_t candidates = 0, accepted = 0;
    int workers = 1;
    bool deferred_sources = false;
    std::size_t inventory_peak_bytes = 0;
};
struct EnumerationOptions {
    // A user filter is serial unless the caller certifies concurrent invocations.
    bool concurrent_filter = false;
    // The exact backend stores symbolic matrices outside Prepared. Its own
    // thermal prefix filter supplies the equivalent source-only flags.
    const std::vector<bool> *thermal_source_only = nullptr;
    EnumerationStats *stats = nullptr;
    std::size_t field_order = 2; // maximum source power in the thermal trace
    bool thermal_markers = false; // two additional equal-time operator supports
    // Also connect components through one common exterior diagonal neighbour.
    bool shared_exterior = false;
};
std::vector<Cluster> enumerate_clusters(const Prepared &, std::size_t order, const Limits &,
                                        Progress = {}, bool zero_temperature = false,
                                        bool excitations = false,
                                        const SymmetryInfo *orbits = nullptr, ClusterFilter = {},
                                        EnumerationOptions = {});
std::vector<Cluster> proper_subsets(const Cluster &);
bool can_contribute(const Prepared &, const Cluster &, std::size_t order, bool excitations);
// Conservative minimum total order through the requested source power.
std::size_t thermal_minimum_order(const Prepared &, const Cluster &, std::size_t field_order = 2);
bool thermal_can_contribute(const Prepared &, const Cluster &, std::size_t order);
Matrix cluster_operator(const Prepared &, const Cluster &, const Basis &, bool observable = false);
Sparse sparse_cluster_operator(const Prepared &, const Cluster &, const Basis &,
                               bool observable = false);
} // namespace glc
