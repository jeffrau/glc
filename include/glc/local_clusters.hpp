#pragma once
#include "glc/local_system.hpp"
#include "glc/pairs.hpp"
namespace glc {
// Operators use the same physical basis as h0. A component has its own
// fractional center, regardless of the vertices supporting its operator.
struct ProbeComponent {
    FactoredOperator op;
    Vec3 position = Vec3::Zero();
    std::string id;
};
struct LocalProbe {
    std::string name;
    std::vector<ProbeComponent> components;
};
enum class WaveStorage { automatic, dense, sparse };
struct LocalRequest {
    bool excitations = false, pairs = false, thermal = false;
    bool require_vacuum_bridge = false;
    bool split_components = true;
    // Compatibility with callers that explicitly set the old boolean.
    std::optional<bool> sparse_waves;
    ExcitationSpace levels;
    std::optional<LocalProbe> observable;
    std::vector<LocalProbe> probes;
    Limits limits;
    std::size_t max_local_workspace_bytes = Limits::default_workspace_bytes;
    WaveStorage wave_storage = WaveStorage::automatic;
    std::vector<LocalProbe> thermal_observables;
    // Use the assembled control when disabled. This only affects certified
    // energy-only vacuum calculations, independently of excitation storage.
    bool matrix_free_vacuum = true;
    bool coupled = false; // experimental centered one- and two-particle calculation
    InternalSymmetry internal_symmetry{InternalSymmetry::Mode::automatic, {}};
    std::size_t field_order = 2; // one thermal observable when greater than two
    ThermalPairs thermal_pairs;
    bool conserved_onsite = true;
    bool endpoint_symmetry = true;
    // For local excitation matrices, nullopt selects certified automatic use.
    // True requires a proof before enumeration. False keeps the full catalogue.
    std::optional<bool> occupation_bound;
    WaveStorage storage_mode() const;
};
struct LocalResult : PairResult {
    CompiledModel compiled;
    Series log_partition;
    std::optional<ThermalResult> thermal_response;
    // First-order energy contributions restored once per translation cell.
    std::map<int, Real> conserved_onsite_shifts;
    bool vacuum_bridge = false;
    std::size_t rejected_extensions = 0;
    std::size_t pruned_bridges = 0, max_components = 0;
    std::size_t pruned_endpoint_clusters = 0;
    std::size_t support_limit = 0, peak_batch_workspace = 0;
    bool occupation_bound = false;
    std::size_t occupation_max_vertices = 0, occupation_skips = 0, occupation_rejections = 0;
    std::string occupation_bound_reason;
    std::size_t energy_sum_certificates = 0, removed_source_rows = 0;
    std::size_t charge_certificates = 0, charge_limit_fallbacks = 0, peak_charge_entries = 0;
    std::size_t representation_certificates = 0, representation_limit_fallbacks = 0;
    std::size_t representation_comparisons = 0, peak_rank_columns = 0,
                peak_representation_entries = 0;
    std::size_t compact_representation_solves = 0;
    Real peak_forbidden_rhs = 0;
    std::size_t compact = 0, exhaustive = 0, peak_workspace = 0;
    std::size_t matrix_free_vacuum_solves = 0;
    // Count actual excitation solves, excluding reused graphs and symmetry images.
    std::size_t dense_wave_solves = 0, sparse_wave_solves = 0, workspace_switches = 0;
};
LocalResult local_expansion(OperatorModel, std::size_t order, const LocalRequest & = {},
                            Progress = {});
} // namespace glc
