#include "glc/json_api.hpp"
#include "quad.hpp"
#include "classical.hpp"
#include "affine_observable.hpp"
#include "glc/band_series.hpp"
#include "glc/frequency_moments.hpp"
#include "glc/pade.hpp"
#include "json_values.hpp"
#include "ground_moments_json.hpp"
#include "renyi_json.hpp"
#include "local_json.hpp"
#ifndef GLC_QUAD
#include "nlce_json.hpp"
#endif
#include "pair_layout.hpp"
#include "pair_target.hpp"
#include "particle_grading.hpp"
#include "site_measurements.hpp"
#include "site_order.hpp"
#include "static_json.hpp"
#include "symmetry_internal.hpp"
#include "symmetry_json.hpp"
#include "thermal_json.hpp"
#ifdef GLC_WITH_EXACT
namespace glc::exact {
Json run(Json, int, Progress, const char *);
}
#endif
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"
#include "glc/isolated_pair.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <set>
#include <stdexcept>
namespace glc {
using json = Json;
// Auxiliary passes and explicit interaction calculations retain their own routes.
static bool ordinary_spin_sectors(const json &input) {
    const auto &e = input.at("expansion");
    return (e.at("kind") == "ising" ||
            (e.at("kind") == "high_field" && e.contains("reference_fields") &&
             !e.value("excitations", false))) &&
           !e.contains("excitation_levels") && !e.value("two_particle", false) &&
           !e.contains("isolated_pair") &&
           !input.contains("dynamics") && !input.contains("static_response") &&
           !input.contains("static_structure");
}

// Compact level indexing and the energy-only defaults exclude insertions.
static bool plain_spin_sites(const json &input) {
    return ordinary_spin_sectors(input) && !input.contains("observable");
}

static bool energy_sites(const json &input) {
    return plain_spin_sites(input) && !input.at("expansion").value("excitations", false);
}

static bool compact_spin_input(const json &input) {
    if (!plain_spin_sites(input) || input.contains("ground_frequency_moments") ||
        input.contains("renyi_entropy"))
        return false;
    const auto &e = input.at("expansion");
    const bool energy = !e.value("excitations", false);
    return input.value("limits", json::object()).value("site_level_bound", energy) &&
           e.value("algorithm", energy ? "sites" : "clusters") == "sites";
}

static Model parse_model(const json &j, bool compact = false) {
    if(is_local_model(j)) throw std::invalid_argument("unsupported operation for a local-system model");
    Model m;
    m.name = j.value("name", std::string("model"));
    m.dimension = j.value("dimension", 1);
    m.mu_b = j.value("mu_b", Real(1));
    if (j.contains("field"))
        m.field = vec(j.at("field"));
    if (j.contains("lattice"))
        m.lattice = tensor(j.at("lattice"));
    for (const auto &s : j.at("sites")) {
        if (s.contains("particle_grading"))
            throw std::invalid_argument("place particle_grading under expansion");
        if (s.contains("spin"))
            throw std::invalid_argument(
                "native JSON sites require twice_spin. Convert Python requests with glc.native_input");
        if (s.contains("twice_spin") &&
            (!s.at("twice_spin").is_number_integer() || s.at("twice_spin") < 1 ||
             s.at("twice_spin") >= std::numeric_limits<int>::max()))
            throw std::invalid_argument("twice_spin must be a positive integer with 2S+1 in the index range");
        Atom a;
        a.twice_spin = s.value("twice_spin", 1);
        if (s.contains("onsite") && a.twice_spin > 100)
            throw std::invalid_argument("spin above 50 requires compact site levels without onsite matrices");
        if (s.contains("position"))
            a.position = vec(s.at("position"));
        if (s.contains("g"))
            a.g = tensor(s.at("g"));
        if (s.contains("onsite"))
            a.onsite = matrix(s.at("onsite"), a.twice_spin + 1);
        if (s.contains("field"))
            a.field = vec(s.at("field"));
        m.atoms.push_back(std::move(a));
    }
    for (const auto &s : j.value("bonds", json::array())) {
        Bond b;
        b.a = s.at("a");
        b.b = s.at("b");
        const auto &d = s.at("delta");
        if (!d.is_array() || d.empty() || d.size() > 3)
            throw std::invalid_argument("bond delta must have 1..3 integer entries");
        for (std::size_t k = 0; k < d.size(); ++k) {
            if (!d[k].is_number_integer())
                throw std::invalid_argument("bond translations must be integers");
            b.displacement[k] = d[k];
        }
        b.exchange = tensor(s.at("J"));
        m.bonds.push_back(b);
    }
    if (compact)
        m.validate_site_input();
    else
        m.validate();
    return m;
}
static Observable parse_observable(const json &j, const Model &m) {
    if (!j.contains("observable"))
        return {};
    const auto &q = j.at("observable");
    std::string kind = q.value("kind", std::string("spin"));
    if (kind == "spin" || kind == "moment") {
        auto spin = parse_spin_probe(q, m.atoms.size());
        return spin_observable(m, spin.direction, spin.weights, kind == "moment");
    }
    if (kind == "bond" && q.contains("matrices")) {
        const auto ids = q.at("bond_indices").get<std::vector<int>>();
        const auto &matrices = q.at("matrices");
        if (q.contains("tensor") || q.contains("tensors") || !matrices.is_array() ||
            matrices.size() != ids.size() || ids.empty() ||
            std::set<int>(ids.begin(), ids.end()).size() != ids.size())
            throw std::invalid_argument("expected one matrix per distinct oriented bond");
        auto out = spin_observable(m, Vec3::Zero());
        out.name = "bond_operator";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            int k = ids[i];
            if (k < 0 || k >= int(m.bonds.size()))
                throw std::invalid_argument("invalid bond index");
            out.bonds[k] = matrix(matrices[i], int(out.bonds[k].rows()));
        }
        return out;
    }
    if (kind == "bond" && q.contains("tensors")) {
        const auto ids = q.at("bond_indices").get<std::vector<int>>();
        const auto &tensors = q.at("tensors");
        if (q.contains("tensor") || !tensors.is_array() || tensors.size() != ids.size() ||
            ids.empty() || std::set<int>(ids.begin(), ids.end()).size() != ids.size())
            throw std::invalid_argument("expected one tensor per distinct oriented bond");
        auto out = spin_observable(m, Vec3::Zero());
        out.name = "bond_operator";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int k = ids[i];
            auto value = bond_observable(m, {k}, tensor(tensors[i]));
            out.bonds[k] = std::move(value.bonds[k]);
        }
        return out;
    }
    if (kind == "bond")
        return bond_observable(m, q.at("bond_indices").get<std::vector<int>>(),
                               tensor(q.at("tensor")));
    if (kind == "onsite") {
        auto observable = spin_observable(m, Vec3::Zero());
        const auto &matrices = q.at("matrices");
        if (matrices.size() != m.atoms.size())
            throw std::invalid_argument("onsite observable needs one matrix per sublattice");
        for (std::size_t a = 0; a < m.atoms.size(); ++a)
            observable.onsite[a] = matrix(matrices[a], m.atoms[a].twice_spin + 1);
        observable.name = q.value("name", std::string("onsite_operator"));
        return observable;
    }
    throw std::invalid_argument("unknown observable kind");
}
static Observable thermal_observable(const json &q, const Model &m) {
    const auto kind = q.value("kind", "spin");
    if (kind != "spin" && kind != "moment") {
        for (const auto &[key, value] : q.items()) {
            if (key == "name" || key == "kind" || (kind == "onsite" && key == "matrices") ||
                (kind == "bond" && (key == "bond_indices" || key == "tensor" ||
                                    key == "tensors" || key == "matrices")))
                continue;
            throw std::invalid_argument("unknown " + kind + " thermal observable key: " + key);
        }
    }
    if (kind == "bond") {
        const auto &ids = q.at("bond_indices");
        std::set<int> seen;
        if (!ids.is_array() || ids.empty())
            throw std::invalid_argument("thermal bond probe needs bond_indices");
        for (const auto &id : ids)
            if (!id.is_number_integer() || id < 0 || id >= m.bonds.size() ||
                !seen.insert(id.get<int>()).second)
                throw std::invalid_argument("invalid or duplicate thermal bond index");
    }
    auto op = parse_observable(json{{"observable", q}}, m);
    op.name = q.at("name").get<std::string>();
    return op;
}
static std::vector<Observable> thermal_observables(const json &input, const Model &m) {
    std::vector<Observable> batch;
    for (const auto &q : input.at("observables"))
        batch.push_back(thermal_observable(q, m));
    return batch;
}
// Zero is an exact opt-out, including for route selection and pruning.
static std::vector<Real> parse_auxiliary_field(const json &input, bool coupled) {
    const auto &e = input.at("expansion");
    const auto &model = input.at("model");
    auto misplaced = [](const json &j) {
        return j.contains("auxiliary_field") || j.contains("auxiliary_fields");
    };
    if (misplaced(input) || misplaced(model) || e.contains("auxiliary_fields") ||
        (model.contains("sites") && std::any_of(model.at("sites").begin(),
                                                model.at("sites").end(), misplaced)))
        throw std::invalid_argument("place auxiliary_field under expansion");
    if (!e.contains("auxiliary_field"))
        return {};
    if (e.at("kind") != "ising" || is_local_model(model))
        throw std::invalid_argument("auxiliary_field requires ordinary Ising spins");
    // The exact parser checks zero using the original decimal/rational tokens.
    if (e.value("arithmetic", "floating") == "rational")
        return {};
    const auto &value = e.at("auxiliary_field");
    const auto count = model.at("sites").size();
    if (value.is_array() && (value.empty() || value.size() != count))
        throw std::invalid_argument("auxiliary_field needs one strength per basis site");
    std::vector<Real> fields;
    for (std::size_t a = 0; a < count; ++a) {
        const auto &t = value.is_array() ? value.at(a) : value;
        if (!t.is_number() || !std::isfinite(t.get<Real>()))
            throw std::invalid_argument("auxiliary_field requires finite real strengths in floating arithmetic");
        fields.push_back(t.get<Real>());
    }
    if (std::all_of(fields.begin(), fields.end(), [](Real x) { return x == 0; }))
        return {};
    // coupled_json has already required floating interaction clusters,
    // ordinary axes, translations and no static insertions.
    if (coupled)
        return fields;
    if (e.value("arithmetic", "floating") != "floating" ||
        e.value("algorithm", "sites") != "sites" || !ordinary_spin_sectors(input) ||
        input.contains("observables") ||
        ((e.value("excitations", false) || input.contains("observable")) &&
         input.value("limits", json::object()).value("site_level_bound", false)))
        throw std::invalid_argument("auxiliary_field requires floating Ising sites with energy, "
                                    "an observable or ordinary one-particle excitations. "
                                    "site_level_bound requires energy alone");
    return fields;
}

static std::vector<Real> check_expansion_request(const json &input, bool coupled = false) {
    if (input.contains("frequency_moments") || input.at("expansion").at("kind") == "frequency_moments")
        throw std::invalid_argument("use frequency_moments as a standalone calculation");
    check_thermal_request(input);
    auto auxiliary = parse_auxiliary_field(input, coupled);
    const auto &expansion = input.at("expansion");
    if (input.contains("internal_symmetry") || input.at("model").contains("internal_symmetry") ||
        (input.contains("limits") && input.at("limits").contains("internal_symmetry")) ||
        (expansion.contains("internal_symmetry") &&
         (coupled || expansion.at("kind") != "local_product" ||
          expansion.value("arithmetic", "floating") != "floating")))
        throw std::invalid_argument(
            "internal_symmetry requires the ordinary floating local_product expansion");
    const auto &e = input.at("expansion");
    const auto &model = input.at("model");
    auto misplaced = [](const json &j) {
        return j.contains("reference_fields") || j.contains("reference_field");
    };
    if (misplaced(input) || misplaced(model) || e.contains("reference_field") ||
        (model.contains("sites") && std::any_of(model.at("sites").begin(),
                                                model.at("sites").end(), misplaced)))
        throw std::invalid_argument("place reference_fields under expansion, one vector per site");
    const auto algorithm = e.value("algorithm", "clusters");
    if (e.at("kind") == "high_field" && algorithm == "sites" && e.value("two_particle", false))
        throw std::invalid_argument("two_particle requires clusters, including with reference_fields");
    if (e.at("kind") == "high_field" && algorithm == "sites" && !energy_sites(input))
        throw std::invalid_argument("high-field sites require reference_fields and energy only");
    if (e.contains("reference_fields") &&
        (e.at("kind") != "high_field" || e.contains("reference_axes") ||
         (algorithm != "clusters" && algorithm != "sites") || is_local_model(input.at("model")) ||
         e.value("arithmetic", "floating") != "floating"))
        throw std::invalid_argument(
            "reference_fields requires floating high_field spins without reference_axes");
    if (input.contains("particle_grading") || input.at("model").contains("particle_grading"))
        throw std::invalid_argument("place particle_grading under expansion");
    if (e.contains("isolated_pair")) {
        const auto &v = e.at("isolated_pair");
        if (!v.is_object() || v.size() != 1 || !v.contains("bare_energy") ||
            !v.at("bare_energy").is_number())
            throw std::invalid_argument("isolated_pair requires a numeric bare_energy");
        if (e.value("two_particle", false) || e.contains("excitation_levels"))
            throw std::invalid_argument("isolated_pair conflicts with two_particle or excitation_levels");
        if (is_local_model(input.at("model")) ||
            (e.at("kind") != "high_field" && e.at("kind") != "ising") ||
            e.value("arithmetic", "floating") != "floating" ||
            e.value("algorithm", "clusters") != "clusters")
            throw std::invalid_argument("isolated_pair requires floating high_field or ising spin clusters");
    }
    if (e.contains("particle_grading") &&
        (e.at("kind") != "high_field" || (!e.value("two_particle", false) && !e.contains("isolated_pair")) ||
         e.value("arithmetic", "floating") != "floating" || is_local_model(input.at("model"))))
        throw std::invalid_argument(
            "particle_grading requires floating high_field spin pairs with two_particle=true or isolated_pair");
    return auxiliary;
}

static Reference parse_reference(const json &e, const Model &m, const std::vector<Real> &auxiliary) {
    Reference ref;
    if (e.at("kind") == "ising") {
        ref.kind = Reference::Kind::Ising;
        ref.auxiliary_field = auxiliary;
        for (const auto &axis : e.at("reference_axes"))
            ref.axes.push_back(vec(axis));
    }
    if (e.contains("reference_fields")) {
        const auto &fields = e.at("reference_fields");
        if (!fields.is_array() || fields.size() != m.atoms.size() || fields.empty())
            throw std::invalid_argument("reference_fields needs one vector per basis site");
        for (const auto &row : fields) {
            if (!row.is_array() || row.size() != 3 ||
                !std::all_of(row.begin(), row.end(), [](const json &x) { return x.is_number(); }))
                throw std::invalid_argument("reference_fields entries need three real components");
            ref.fields.push_back(vec(row));
        }
    }
    return ref;
}

static ParticleNumbers parse_numbers(const json &e, const Model &m) {
    if (!e.contains("particle_grading"))
        return {};
    const auto &list = e.at("particle_grading");
    if (!list.is_array() || list.size() != m.atoms.size())
        throw std::invalid_argument("particle_grading needs one entry per site in the unit cell");
    ParticleNumbers result(list.size());
    for (std::size_t i = 0; i < list.size(); ++i) {
        const auto &entry = list[i];
        if (entry == "auto")
            continue;
        if (!entry.is_object() || entry.size() != 1 || !entry.contains("number"))
            throw std::invalid_argument(
                "particle_grading entry must be 'auto' or an object with a number matrix");
        const auto &op = entry.at("number");
        const int d = m.atoms[i].twice_spin + 1;
        if (!op.is_array() || int(op.size()) != d)
            throw std::invalid_argument("particle_grading number matrix has wrong dimension");
        for (const auto &row : op) {
            if (!row.is_array() || int(row.size()) != d)
                throw std::invalid_argument("particle_grading number matrix must be square");
            for (const auto &v : row)
                if (!v.is_number() && !(v.is_array() && v.size() == 2 && v[0].is_number() &&
                                        v[1].is_number()))
                    throw std::invalid_argument(
                        "particle_grading entries must be real numbers or [real, imaginary]");
        }
        result[i] = matrix(op, d);
    }
    return result;
}

static json encode_grading(const std::vector<ParticleFrame> &frames) {
    json result = json::array();
    for (const auto &f : frames) {
        json j = {{"site", result.size()}, {"source", f.explicit_number ? "explicit" : "axial"},
                  {"vacuum_energy", f.vacuum_energy}, {"gaps", f.gaps},
                  {"double_interaction", f.double_interaction},
                  {"basis", encode_matrix(f.basis)}, {"relative_residual", f.relative_residual}};
        if (!f.explicit_number)
            j["axis"] = {f.axis[0], f.axis[1], f.axis[2]};
        // Order of columns is grade. Report <n|S^alpha|0> in laboratory coordinates.
        Matrix transitions(f.basis.rows(), 3);
        auto spin = spin_matrices(f.basis.rows() - 1);
        for (int k = 0; k < 3; ++k)
            transitions.col(k) = f.basis.adjoint() * (spin[k] * f.basis.col(0));
        j["spin_from_vacuum"] = encode_matrix(transitions);
        result.push_back(std::move(j));
    }
    return result;
}

static json encode_pair_block(const PairInteraction &p, const GroundResult &ground) {
    std::map<PairType, std::size_t> index;
    for (const auto &[key, values] : p.coefficients) {
        index.try_emplace(key.row, 0);
        index.try_emplace(key.column, 0);
    }
    for (const auto &probe : p.transitions)
        for (const auto &[key, values] : probe)
            index.try_emplace(key.row, 0);
    if (p.coupled)
        for (const auto &[key, values] : p.coupled->conversion)
            index.try_emplace(key.row, 0);
    json types = json::array(), entries = json::array();
    for (auto &[type, i] : index) {
        i = types.size();
        types.push_back({{"a", type.a}, {"b", type.b}, {"relative", type.relative}});
    }
    for (const auto &[key, values] : p.coefficients) {
        json coefficients = json::array();
        for (auto value : values)
            coefficients.push_back(complex_number(value));
        entries.push_back({{"row", index.at(key.row)},
                           {"column", index.at(key.column)},
                           {"displacement", key.displacement},
                           {"coefficients", std::move(coefficients)}});
    }
    json encoded = {
        {"schema_version", p.double_occupancy ? 2 : 1},
        {"gauge", "PCAT"},
        {"statistics", p.double_occupancy ? "normalized_spin_deviations" : "unordered_hard_core"},
        {"compact_solves", p.compact_solves},
        {"full_solves", p.full_solves},
        {"largest_pair_history_entries", p.largest_pair_history},
        {"variable", "lambda"},
        {"known_order", p.order},
        {"pair_types", std::move(types)},
        {"interaction", std::move(entries)},
        {"cluster_count", p.clusters},
        {"largest_cluster_states", p.largest_states},
        {"largest_pair_block", p.largest_pair_block},
        {"forbidden_weight_residual", p.forbidden_weight_residual},
        {"symmetry", "translations"},
        {"workers", p.batching.workers}};
    if (p.coupled) {
        encoded["gauge"] = "centered_polar";
        auto &single = encoded["single_block"] = json::array();
        auto &conversion = encoded["conversion"] = json::array();
        auto encode = [](const auto &v) {
            json a = json::array();
            for (auto z : v) {
                if (!std::isfinite(std::abs(z)))
                    throw std::runtime_error("nonfinite coupled coefficient");
                a.push_back(complex_number(z));
            }
            return a;
        };
        for (const auto &[key, c] : p.coupled->single)
            single.push_back({{"a", key.a},
                              {"b", key.b},
                              {"delta", key.displacement},
                              {"coefficients", encode(c)}});
        for (const auto &[key, c] : p.coupled->conversion)
            conversion.push_back({{"row", index.at(key.row)},
                                  {"single", key.single},
                                  {"displacement", key.displacement},
                                  {"coefficients", encode(c)}});
    }
    if (p.batching.cluster_limit) {
        const auto &b = p.batching;
        encoded["hamiltonian_workers"] = b.hamiltonian_workers;
        encoded["response_workers"] = b.response_workers;
        encoded["kernel_batching"] = {{"cluster_limit", b.cluster_limit},
                                      {"nonempty_batches", b.batches},
                                      {"evaluated_kernels", b.solves},
                                      {"largest_kernel_batch", b.largest_batch},
                                      {"workspace_target_bytes", b.workspace_limit},
                                      {"largest_job_workspace_estimate", b.largest_job_bytes},
                                      {"peak_batch_workspace_estimate", b.peak_batch_bytes}};
    }
    if (p.pruned_probe_solves)
        encoded["probe_support"] = {
            {"solves", p.pruned_probe_solves},
            {"factorized_solves", p.factorized_probe_solves},
            {"batch_splits", p.probe_batch_splits},
            {"largest_candidate_states", p.largest_probe_candidates},
            {"largest_source_entries", p.largest_source_entries},
            {"largest_unpacked_source_entries", p.largest_unpacked_source_entries}};
    if (!p.transitions.empty()) {
        encoded["probes"] = json::array();
        for (std::size_t j = 0; j < p.transitions.size(); ++j) {
            json amplitudes = json::array();
            for (const auto &[key, values] : p.transitions[j]) {
                json coefficients = json::array();
                for (Complex z : values)
                    coefficients.push_back(complex_number(z));
                amplitudes.push_back({{"row", index.at(key.row)},
                                      {"component", key.component},
                                      {"displacement", key.displacement},
                                      {"coefficients", std::move(coefficients)}});
            }
            encoded["probes"].push_back({{"name", ground.transitions[j].name},
                                         {"transition_amplitudes", std::move(amplitudes)}});
        }
    }
    return encoded;
}

json encode_pairs(const PairResult &result) {
    return encode_pair_block(result.pairs, result.ground);
}

static json encode_isolated(const Model &m, const IsolatedPairResult &r, const json &expansion,
                            json &series) {
    auto block = encode_pair_block(r.shell, r.ground);
    block["hamiltonian"] = std::move(block.at("interaction"));
    block.erase("interaction");
    block["gauge"] = "energy-ordered PCAT";
    block["bare_energy"] = r.bare_energy;
    block["free_pair_separation"] = r.separation;
    block["bare_status"] = r.status;
    block["normalization"] = "vacuum-subtracted excitation energy, integrated tensor per spin";
    block["reference"] = expansion.at("kind");
    block["response_clusters"] = r.ground.response_clusters;
    for (int j = 0; j < int(r.shell.transitions.size()); ++j) {
        auto &pos = block["probes"][j]["positions"];
        pos = json::array();
        for (const auto &x : r.ground.transitions[j].positions)
            pos.push_back({x[0], x[1], x[2]});
    }
    auto &points = block["momenta"];
    points = json::array();
    const auto qs = expansion.value("momenta", json::array({json::array({0, 0, 0})}));
    if (!qs.is_array())
        throw std::invalid_argument("isolated_pair momenta must be an array");
    for (const auto &entry : qs) {
        auto result = isolated_pair_series(m, r, vec(entry));
        auto label = "_q" + std::to_string(points.size());
        json poles = json::array();
        for (const auto &p : result.poles) {
            auto name = "isolated_pair_energy" + label + "_pole" + std::to_string(poles.size());
            Series energy(r.shell.order);
            energy.c = p.energy;
            series[name] = encode_series(energy, "lambda", "isolated pair excitation energy");
            poles.push_back({{"status", p.status}, {"energy", p.energy}, {"series_key", name},
                             {"multiplicity", p.multiplicity}, {"splitting_order", p.splitting_order},
                             {"vector_order", p.vector_order}});
            if (!p.tensor.empty()) {
                poles.back()["amplitude_order"] = p.amplitude_order;
                poles.back()["tensor_order"] = p.tensor.size() - 1;
                poles.back()["tensor"] = encode_matrices(p.tensor);
            }
        }
        json point = {{"q", entry}, {"poles", std::move(poles)}};
        if (!result.total_tensor.empty()) {
            point["total_tensor_series"] = encode_matrices(result.total_tensor);
            for (int j = 0; j < int(r.shell.transitions.size()); ++j) {
                auto name = "isolated_pair_weight" + label + "_probe" + std::to_string(j);
                Series weight(r.shell.order);
                for (std::size_t n = 0; n <= r.shell.order; ++n)
                    weight.c[n] = checked_real(result.total_tensor[n](j, j), "isolated pair weight");
                series[name] = encode_series(weight, "lambda", "integrated isolated pair weight per spin");
                point["weight_series_keys"].push_back(name);
            }
        }
        points.push_back(std::move(point));
    }
    return block;
}

bool has_exact() noexcept {
#ifdef GLC_WITH_EXACT
    return true;
#else
    return false;
#endif
}

#ifndef GLC_QUAD
bool has_quad() noexcept {
#ifdef GLC_WITH_QUAD
    return true;
#else
    return false;
#endif
}

std::string quad_json(std::string_view operation, std::string_view text,
                      std::string_view options, Progress progress) {
#ifdef GLC_WITH_QUAD
    return glc_quad::execute(operation, text, options, std::move(progress));
#else
    (void)operation;
    (void)text;
    (void)options;
    (void)progress;
    throw std::invalid_argument("quad arithmetic requires a build with -DGLC_WITH_QUAD=ON");
#endif
}

static json read_request(std::string_view text, const json &overrides) {
    // Keep ordinary floating files on a single DOM parse. An escaped key
    // can spell "arithmetic", so ambiguous requests take the lossless path.
    if ((!overrides.contains("expansion") || !overrides.at("expansion").contains("arithmetic")) &&
        text.find("arithmetic") == std::string_view::npos &&
        text.find("\\u") == std::string_view::npos) {
        auto input = json::parse(text);
        input.merge_patch(overrides);
        return input;
    }
    // Quote decimal and oversized integer lexemes in a shadow document. The
    // original bytes remain authoritative for the default numeric parser.
    std::string preserved;
    preserved.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
        const auto begin = i;
        if (text[i] == '"') {
            ++i;
            while (i < text.size()) {
                char ch = text[i++];
                if (ch == '"')
                    break;
                if (ch == '\\' && i < text.size())
                    ++i;
            }
        } else if (text[i] == '-' || (text[i] >= '0' && text[i] <= '9')) {
            while (i < text.size() &&
                   std::string_view("-+0123456789.eE").find(text[i]) != std::string_view::npos)
                ++i;
            auto token = text.substr(begin, i - begin);
            if (token.size() > 18 || token.find_first_of("eE.") != std::string_view::npos) {
                preserved += '"';
                preserved += token;
                preserved += '"';
                continue;
            }
        } else
            ++i;
        preserved += text.substr(begin, i - begin);
    }
    bool duplicate = false;
    std::vector<std::set<std::string>> keys;
    auto input = json::parse(preserved, [&](int, json::parse_event_t event, json &value) {
        if (event == json::parse_event_t::object_start)
            keys.emplace_back();
        if (event == json::parse_event_t::key &&
            !keys.back().insert(value.get<std::string>()).second)
            duplicate = true;
        if (event == json::parse_event_t::object_end)
            keys.pop_back();
        return true;
    });
    if (duplicate)
        throw std::invalid_argument("duplicate JSON object key");
    input.merge_patch(overrides);
    if (input.at("expansion").value("arithmetic", "floating") == "floating") {
        input = json::parse(text);
        input.merge_patch(overrides);
    }
    return input;
}

std::string run_json_string(std::string_view text, const json &overrides, Progress progress,
                            int override_order, int indent) {
    auto input = read_request(text, overrides);
    if (input.at("expansion").value("arithmetic", "floating") == "quad") {
        json patch = overrides;
        if (override_order >= 0)
            patch["expansion"]["order"] = override_order;
        return quad_json("run", text, patch.dump(), std::move(progress));
    }
    return run_json(input, override_order, std::move(progress)).dump(indent);
}

json run_json_text(std::string_view text, const json &overrides, Progress progress,
                   int override_order) {
    auto input = read_request(text, overrides);
    if (input.at("expansion").value("arithmetic", "floating") == "quad")
        return json::parse(run_json_string(text, overrides, std::move(progress), override_order));
    return run_json(input, override_order, std::move(progress));
}
#endif

static json calculate(const json &input, int override_order, Progress progress,
                      bool covariance_only, bool coupled = false) {
    const bool moments = input.contains("ground_frequency_moments");
    const bool renyi = input.contains("renyi_entropy");
    if (renyi && (coupled || covariance_only || override_order > 22))
        throw std::invalid_argument("incompatible experimental Renyi request");
    if (renyi)
        experimental::check_ground_options(input, true);
    if (!moments && !renyi && input.contains("experimental"))
        throw std::invalid_argument("missing or unsupported experimental measurement");
    if (moments) {
        if (coupled || covariance_only || override_order > 22)
            throw std::invalid_argument("incompatible experimental ground moment request");
        experimental::check_moment_request(input);
    }
    const auto auxiliary = check_expansion_request(input, coupled);
    const auto &request = input.at("expansion");
    if (request.at("kind") == "local_product" || is_local_model(input.at("model")))
        return run_local_json(input, override_order, std::move(progress), GLC_VERSION, false,
                              covariance_only, coupled);
    if (has_static_request(input) && (request.value("arithmetic", "floating") != "floating" ||
                                      (request.value("algorithm", "clusters") != "clusters" &&
                                       request.value("algorithm", "clusters") != "sites")))
        throw std::invalid_argument("static_response and static_structure require floating "
                                    "zero-temperature interaction or site clusters");
    const bool direct = request.contains("isolated_pair");
    const bool pairs = direct || request.value("two_particle", false);
    auto mode = request.value("arithmetic", "floating");
    if (pairs) {
        if (mode != "floating")
            throw std::invalid_argument("two_particle requires floating arithmetic");
        if ((request.at("kind") != "high_field" && request.at("kind") != "ising") ||
            request.value("algorithm", "clusters") != "clusters")
            throw std::invalid_argument("two_particle requires high_field or ising and algorithm=clusters");
        if (request.at("kind") == "ising" && !request.contains("reference_axes"))
            throw std::invalid_argument("Ising two_particle requires reference_axes");
        if (!request.value("excitations", true))
            throw std::invalid_argument("two_particle conflicts with excitations=false");
    }
    if (mode == "rational") {
#ifdef GLC_WITH_EXACT
        return exact::run(input, override_order, std::move(progress), GLC_VERSION);
#else
        throw std::invalid_argument("rebuild with -DGLC_WITH_EXACT=ON for rational arithmetic");
#endif
    }
    if (mode != "floating")
        throw std::invalid_argument("unknown expansion.arithmetic: " + mode);
    const bool level_bound = input.value("limits", json::object()).value("site_level_bound", false);
    if (level_bound && (input.contains("observable") || input.contains("dynamics")))
        throw std::invalid_argument("site_level_bound excludes inserted observables and probes");
    Model m = parse_model(input.at("model"), compact_spin_input(input));
    Observable q = parse_observable(input, m);
    const auto &expansion = input.at("expansion");
    std::string kind = expansion.at("kind");
    std::vector<Observable> probes;
    if (input.contains("dynamics")) {
        if (kind == "high_temperature")
            throw std::invalid_argument(
                "one-particle dynamical weights require a zero-temperature expansion");
        for (const auto &entry : input.at("dynamics").at("probes")) {
            auto probe = parse_observable(json{{"observable", entry}}, m);
            probe.name = entry.value("name", std::string("probe_") + std::to_string(probes.size()));
            probes.push_back(std::move(probe));
        }
        if (probes.empty())
            throw std::invalid_argument("dynamics.probes must contain at least one probe");
    }
    int requested = override_order >= 0 ? override_order : expansion.value("order", 4);
    if (requested < 0)
        throw std::invalid_argument("order must be nonnegative");
    std::size_t order = requested;
    Limits limits;
    const auto &l = input.value("limits", json::object());
    if (l.contains("max_states")) {
        const auto &v = l.at("max_states");
        if (!v.is_number_integer() || v <= 0 || v > std::numeric_limits<int>::max())
            throw std::invalid_argument("max_states must be a positive integer in the state index range");
        limits.max_states = v.get<std::size_t>();
    }
    if (l.contains("max_support_workspace_bytes")) {
        const auto &v = l.at("max_support_workspace_bytes");
        if (!v.is_number_integer() || v <= 0)
            throw std::invalid_argument("max_support_workspace_bytes must be a positive integer");
        limits.max_support_workspace_bytes = v.get<std::size_t>();
    }
    if (l.contains("max_local_workspace_bytes")) {
        const auto &v = l.at("max_local_workspace_bytes");
        if (!v.is_number_integer() || v <= 0)
            throw std::invalid_argument("max_local_workspace_bytes must be a positive integer");
        limits.max_dense_workspace_bytes = v.get<std::size_t>();
    }
    limits.max_clusters = l.value("max_clusters", limits.max_clusters);
    limits.kernel_cache_bytes = l.value("kernel_cache_bytes", std::size_t{64 * 1024 * 1024});
    limits.selection_rules = l.value("selection_rules", true);
    limits.parallel_enumeration = l.value("parallel_enumeration", true);
    limits.thermal_defer_sources = l.value("thermal_defer_sources", true);
    limits.thermal_profile = l.value("thermal_profile", false);
    limits.thermal_parallel_prepare = l.value("thermal_parallel_prepare", true);
    limits.thermal_connected_subsets = l.value("thermal_connected_subsets", true);
    limits.sector_blocks = l.value("sector_blocks", true);
    limits.thermal_graphs = l.value("thermal_graphs", true);
    limits.high_field_graphs = l.value("high_field_graphs", true);
    limits.high_field_orbits = l.value("high_field_orbits", true);
    limits.excitation_graphs = l.value("excitation_graphs", true);
    limits.pair_probe_pruning = l.value("pair_probe_pruning", true);
    limits.thermal_orbits = l.value("thermal_orbits", true);
    limits.thermal_scalar_sources = l.value("thermal_scalar_sources", true);
    limits.thermal_real_arithmetic = l.value("thermal_real_arithmetic", true);
    limits.thermal_half_powers = l.value("thermal_half_powers", true);
    limits.thermal_spin_flip = l.value("thermal_spin_flip", true);
    limits.thermal_sparse_weights = l.value("thermal_sparse_weights", true);
    limits.thermal_leaf_components = l.value("thermal_leaf_components", true);
    limits.thermal_path_weights = l.value("thermal_path_weights", true);
    limits.thermal_bridge_responses = l.value("thermal_bridge_responses", true);
    limits.thermal_pendant_cycle_weights = l.value("thermal_pendant_cycle_weights", true);
    limits.thermal_bicyclic_weights = l.value("thermal_bicyclic_weights", true);
    limits.thermal_next_cycle_weights = l.value("thermal_next_cycle_weights", true);
    limits.thermal_next_path_weights = l.value("thermal_next_path_weights", true);
    limits.thermal_exact_zeros = l.value("thermal_exact_zeros", true);
    limits.thermal_order_bound_zeros = l.value("thermal_order_bound_zeros", true);
    limits.thermal_known_prefixes = l.value("thermal_known_prefixes", true);
    limits.thermal_compensated_sums = l.value("thermal_compensated_sums", true);
    limits.parity_bloch = l.value("parity_bloch", true);
    limits.projective_bloch = l.value("projective_bloch", true);
    limits.reuse_response = l.value("reuse_response", true);
    limits.site_graphs = l.value("site_graphs", true);
    limits.compact_states = l.value("compact_states", true);
    limits.ising_boundary_reuse = l.value("ising_boundary_reuse", true);
    limits.rectangle_real_arithmetic = l.value("rectangle_real_arithmetic", true);
    limits.rectangle_order_cone = l.value("rectangle_order_cone", true);
    limits.reference_certificate = l.value("reference_certificate", true);
    limits.require_site_certificate = l.value("require_site_certificate", false);
    limits.site_level_bound = level_bound;
    limits.automatic_site_levels = !l.contains("site_level_bound");
    limits.automatic_ising_sites = false;
    limits.automatic_reference_field_sites = false;
    limits.reference_observable_identity = l.value("reference_observable_identity", true);
    limits.site_orbits = l.value("site_orbits", true);
    limits.site_charge_pruning = l.value("site_charge_pruning", true);
    limits.site_independent_set_pruning = l.value("site_independent_set_pruning", true);
    limits.threads = l.value("threads", 1);
    limits.worker_batch_size = l.value("worker_batch_size", std::size_t(0));
    const auto &sym = input.value("symmetry", json::object());
    limits.use_symmetry = sym.value("enabled", false);
    limits.symmetry_geometry_tolerance = sym.value("geometry_tolerance", 1e-6L);
    limits.symmetry_tensor_tolerance = sym.value("tensor_tolerance", 1e-12L);
    json reports;
    if (extended_symmetry(input) || input.contains("observables"))
        parse_symmetry(input, limits, reports);
    json out = {{"schema_version", 1},
                {"software_version", GLC_VERSION},
                {"computed_order", order},
                {"model", m.name},
                {"input", input},
                {"coefficient_convention",
                 "coefficient[n] multiplies variable^n; ordinary Taylor coefficients"},
                {"arithmetic_decimal_digits", std::numeric_limits<Real>::digits10},
                {"sites_per_cell", m.atoms.size()}};
    auto add = [&](std::string name, const Series &s, std::string variable) {
        out["series"][name + "_per_cell"] = encode_series(s, variable, "per translation cell");
        out["series"][name + "_per_site"] = encode_series((Real(1) / m.atoms.size()) * s, variable,
                                                          "per spin site, averaged over the basis");
    };
    if (kind == "high_temperature") {
        const auto field_order = expansion.value("field_order", std::size_t{2});
        if (expansion.contains("field_order") && field_order > order)
            throw std::invalid_argument("field_order exceeds thermal order");
        run_static_json<Observable>(
            out, input, limits, int(m.atoms.size()),
            [&](const json &part) { return thermal_observable(part, m); },
            [&](const StaticRequest<Observable> &req) {
                return thermal_covariance(m, order, req, progress);
            });
        if (covariance_only)
            return out;
        run_thermal_moments<Observable>(out, input, m, order, limits,
            [&](const json &part) { return thermal_observable(part, m); }, progress);
        const bool multi = input.contains("observables");
        auto r = multi ? thermal_response(m, thermal_observables(input, m), order, limits, progress,
                                          field_order, thermal_pairs(input))
                       : high_temperature(m, q, order, limits, progress, field_order);
        if (field_order > 2) {
            limits.thermal_path_weights = false;
            limits.thermal_known_prefixes = false;
            limits.thermal_spin_flip = false;
            if (!multi)
                field_output(out, r, [&](const std::string &name, const Series &s) {
                    add(name, s, "beta");
                });
        }
        if (multi) {
            limits.thermal_known_prefixes = false;
            limits.thermal_spin_flip = false;
            thermal_output(out, r, [&](const std::string &name, const Series &s) {
                add(name, s, "beta");
            });
            quantum_spatial_response<Observable>(
                out, input, m, order, limits, int(m.atoms.size()),
                [&](const json &q) { return thermal_observable(q, m); }, progress);
        }
        out["backend"] = kind;
        out["enumeration"] = encode_enumeration(r.enumeration);
        if (r.work_seconds.empty())
            out["phase_seconds"]["enumeration"] = r.enumeration_seconds;
        else {
            out["phase_seconds"] = r.phase_seconds;
            out["thermal_work_seconds"] = r.work_seconds;
        }
        out["worker_threads"] = r.worker_threads;
        out["kernel_batching"] = {{"cluster_limit", r.cluster_batch_limit},
                                  {"nonempty_batches", r.worker_batches},
                                  {"evaluated_kernels", r.batched_kernels},
                                  {"largest_kernel_batch", r.largest_worker_batch}};
        out["forbidden_weight_residual"] = double(r.forbidden_weight_residual);
        out["forbidden_weight_relative_residual"] = double(r.forbidden_weight_relative_residual);
        out["cluster_count"] = r.clusters;
        out["clusters_pruned"] = r.clusters_pruned;
        out["cluster_orbits"] = r.cluster_orbits;
        out["thermal_leaf_component_bound"] = limits.selection_rules && limits.thermal_leaf_components;
        out["analytic_pendant_cycle_embeddings"] = r.pendant_cycle_embeddings;
        out["analytic_bicyclic_embeddings"] = r.bicyclic_embeddings;
        out["bridge_response_kernels"] = r.bridge_response_kernels;
        out["finite_traces"] = r.finite_traces;
        out["thermal_order_bound_zeros"] = limits.thermal_exact_zeros && limits.thermal_order_bound_zeros;
        out["known_thermal_prefixes"] = {
            {"enabled", limits.thermal_path_weights && limits.thermal_known_prefixes},
            {"embeddings", r.analytic_prefix_embeddings},
            {"maximum_absolute_residual", double(r.analytic_prefix_residual)},
            {"maximum_relative_residual", double(r.analytic_prefix_relative_residual)}};
        out["spin_reversal"] = {{"enabled", limits.sector_blocks && limits.thermal_spin_flip},
                                {"paired_component_embeddings", r.spin_flip_reused_embeddings},
                                {"split_component_embeddings", r.spin_flip_split_embeddings},
                                {"largest_dense_block", r.largest_thermal_block}};
        out["weight_storage"] = {{"sparse", r.sparse_weights},
                                  {"stored", r.stored_cluster_weights},
                                  {"omitted_exact_zero", r.omitted_zero_weights}};
        const bool orbit_enumeration =
            limits.use_symmetry && limits.thermal_orbits && r.symmetry.operations > 1;
        out["enumeration_reduction"] =
            orbit_enumeration ? "verified site-permutation symmetry orbits" : "translation classes";
        out["cluster_limit_counts"] =
            orbit_enumeration ? "stored symmetry-orbit representatives" : "translation classes";
        out["symmetry"] = {{"enabled", limits.use_symmetry},
                           {"candidate_operations", r.symmetry.candidates},
                           {"verified_operations", r.symmetry.operations},
                           {"clusters_reused", r.symmetry.clusters_reused},
                           {"spin_action", "site permutation with spin coordinates held fixed"}};
        out["kernel_cache"] = {{"hits", r.cache.hits},
                               {"misses", r.cache.misses},
                               {"entries", r.cache.entries},
                               {"estimated_bytes", r.cache.bytes}};
        out["kernel_cache"]["key_kind"] =
            limits.thermal_graphs ? "exact colored interaction graph, reduced thermal weight"
                                  : (multi || field_order > 2) ? "disabled" : "exact finite Hamiltonian and source matrices";
        add("log_partition", r.log_partition, "beta");
        add("energy", r.energy, "beta");
        add("heat_capacity_over_kB", r.heat_capacity, "beta");
        add("entropy_over_kB", r.entropy, "beta");
        if (q.enabled) {
            add("observable", r.expectation, "beta");
            add("susceptibility", r.susceptibility, "beta");
            out["source_convention"] = "H(source)=H-source*Q; susceptibility=d<Q>/d(source)";
        }
    } else if (kind == "high_field" || kind == "ising") {
        const auto ref = parse_reference(expansion, m, auxiliary);
        if (renyi) {
            if (l.contains("max_local_dimension"))
                throw std::invalid_argument("max_local_dimension requires a local model");
            auto req = experimental::parse_renyi(input);
            limits.site_clusters = expansion.value("algorithm", kind == "ising" ? "sites" : "clusters") == "sites";
            out["algorithm"] = limits.site_clusters ? "sites" : "clusters";
            out["backend"] = kind;
            auto r = experimental::renyi_entropy(m, ref, int(order), req, limits, progress);
            return experimental::renyi_output(std::move(out), req, r);
        }
        if (moments) {
            const auto &section = input.at("ground_frequency_moments");
            std::vector<Observable> operators;
            if (l.contains("max_local_dimension"))
                throw std::invalid_argument("max_local_dimension requires a local model");
            for (const auto &entry : section.at("probes"))
                operators.push_back(thermal_observable(entry, m));
            limits.site_clusters = expansion.value("algorithm", kind == "ising" ? "sites" : "clusters") == "sites";
            out["algorithm"] = limits.site_clusters ? "sites" : "clusters";
            out["backend"] = kind;
            return experimental::moment_output(std::move(out), experimental::ground_moments(
                m, ref, order, operators, section.at("powers").get<std::vector<int>>(), limits, progress));
        }
        ExcitationSpace excitation_space;
        if (expansion.contains("excitation_levels")) {
            const auto &levels = expansion.at("excitation_levels");
            if (levels.is_string() && levels.get<std::string>() == "all")
                excitation_space = all_local_excitations(m);
            else if (levels.is_array())
                excitation_space.levels = levels.get<std::vector<std::vector<int>>>();
            else
                throw std::invalid_argument(
                    "excitation_levels must be 'all' or one list per sublattice");
            excitation_space = resolve_excitation_space(m, excitation_space);
        }
        bool excitations = pairs || expansion.value("excitations", false) || !probes.empty() ||
                           expansion.contains("excitation_levels");
        std::string algorithm = expansion.value(
            "algorithm", energy_sites(input) || !auxiliary.empty() ? "sites" : "clusters");
        if (algorithm != "clusters" && algorithm != "rectangles" && algorithm != "sites")
            throw std::invalid_argument("unknown zero-temperature algorithm");
        if (algorithm == "rectangles" && symmetry_detail::enabled(limits))
            throw std::invalid_argument("combined symmetry unavailable for rectangles");
        if (algorithm == "rectangles" && excitations)
            throw std::invalid_argument(
                "finite rectangles currently compute ground observables only");
        limits.site_clusters = algorithm == "sites";
        run_static_json<Observable>(
            out, input, limits, int(m.atoms.size()),
            [&](const json &part) {
                auto probe = parse_observable(json{{"observable", part}}, m);
                probe.name = part.value("name", probe.name);
                return probe;
            },
            [&](const StaticRequest<Observable> &req) {
                return static_response(m, ref, order, req, progress);
            });
        GroundResult r;
        int response_workers = 1;
        if (pairs) {
            if (l.contains("max_pair_workspace_bytes")) {
                const auto &v = l.at("max_pair_workspace_bytes");
                if (!v.is_number_integer() || v <= 0)
                    throw std::invalid_argument(
                        "max_pair_workspace_bytes must be a positive integer");
                limits.max_pair_workspace_bytes = v.get<std::size_t>();
            }
            for (const auto &levels : excitation_space.levels)
                if (levels != std::vector<int>{1})
                    throw std::invalid_argument("two_particle requires level 1 on every site");
            auto metadata = [&](json &block, const PairInteraction &data,
                                const std::vector<ParticleFrame> &grading) {
                if (!grading.empty()) {
                    block["particle_grading"] = encode_grading(grading);
                    for (const auto &frame : grading)
                        if (frame.explicit_number) {
                            block["grading_warning"] = particle_grading_warning;
                            break;
                        }
                }
                if (ref.kind == Reference::Kind::Ising) {
                    block["reference"] = "ising";
                    block["one_frozen_solves"] = data.one_frozen_solves;
                    block["two_frozen_solves"] = data.two_frozen_solves;
                    const auto &s = data;
                    block["ising_support"] = {
                        {"conserving", s.ising_conserving},
                        {"parity", s.ising_parity},
                        {"energy", s.ising_energy},
                        {"closed_boundaries", s.closed_boundaries},
                        {"one_frozen_hits", s.one_frozen_hits},
                        {"two_frozen_hits", s.two_frozen_hits},
                        {"frozen_cache_entries", s.frozen_cache_entries},
                        {"frozen_cache_bytes", s.frozen_cache_bytes},
                        {"largest_frozen_states", s.largest_frozen_states},
                        {"compact_frozen_solves", s.compact_frozen},
                        {"full_frozen_solves",
                         s.one_frozen_solves + s.two_frozen_solves - s.compact_frozen}};
                }
                response_workers = data.batching.response_workers;
            };
            if (direct) {
                auto energy = expansion.at("isolated_pair").at("bare_energy").get<Real>();
                auto shell = isolated_pair(m, q, ref, energy, order, limits, progress, probes,
                                           parse_numbers(expansion, m));
                auto &block = out["isolated_pair"];
                block = encode_isolated(m, shell, expansion, out["series"]);
                metadata(block, shell.shell, shell.grading);
                r = std::move(shell.ground);
            } else {
                auto pair_result =
                    pair_detail::expand(m, q, ref, order, limits, progress, probes,
                                        parse_numbers(expansion, m), nullptr, coupled);
                auto &block = out["two_particle"];
                block = encode_pairs(pair_result);
                metadata(block, pair_result.pairs, pair_result.grading);
                if (!probes.empty()) {
                    block["momenta"] = json::array();
                    for (const auto &entry :
                         expansion.value("momenta", json::array({json::array({0, 0, 0})}))) {
                        auto tensors = pair_weight_series(m, pair_result, vec(entry));
                        json keys = json::array();
                        for (std::size_t j = 0; j < probes.size(); ++j) {
                            Series total(order);
                            for (std::size_t n = 0; n <= order; ++n)
                                total.c[n] =
                                    checked_real(tensors[n](j, j), "pair spectral coefficient");
                            auto key = "two_particle_weight_q" +
                                       std::to_string(block["momenta"].size()) + "_probe" +
                                       std::to_string(j);
                            out["series"][key] = encode_series(
                                total, "lambda", "two-particle integrated weight per spin site");
                            keys.push_back(key);
                        }
                        block["momenta"].push_back({{"q", entry},
                                                    {"series_keys", std::move(keys)},
                                                    {"total_tensor_series", encode_matrices(tensors)}});
                    }
                }
                r = std::move(pair_result.ground);
            }
        } else if (algorithm == "rectangles") {
            r = ising_rectangles(m, q, ref, order, limits, progress);
        } else {
            r = zero_temperature(m, q, ref, order, limits, excitations, progress, probes,
                                 excitation_space);
        }
        out["algorithm"] = algorithm;
        if (!r.indexed_levels.empty()) {
            std::vector<int> spins;
            for (const auto &atom : m.atoms)
                spins.push_back(atom.twice_spin);
            auto &bound = out["site_level_bound"];
            bound["physical_twice_spin"] = spins.size() == 1 ? json(spins.front()) : json(spins);
            bound["max_indexed_level"] = spins.size() == 1 ? json(r.indexed_levels.front())
                                                            : json(r.indexed_levels);
            bound["full_multiplet_screen"] = true;
        }
        out["cluster_orbits"] = r.cluster_orbits;
        if (r.cluster_orbits && !r.used_sites)
            out["cluster_orbits_pruned"] = r.cluster_orbits_pruned;
        out["site_pair_creation_bound"] = r.site_pair_creation_bound;
        out["site_independent_set_bound"] = r.site_independent_set_bound;
        out["site_onsite_bound"] = r.site_onsite_bound;
        if (r.site_onsite_bound)
            out["site_support_limit"] = r.site_support_limit;
        out["enumeration_reduction"] = r.cluster_orbits
                                           ? "verified point-group orbit representatives; all "
                                             "translation embeddings accumulated"
                                           : "translation classes";
        out["cluster_limit_counts"] =
            r.cluster_orbits ? "orbit representatives" : "translation classes";
        out["phase_seconds"] = r.phase_seconds;
        if (algorithm != "rectangles")
            out["enumeration"] = encode_enumeration(r.enumeration);
        out["largest_cluster_states"] = r.largest_cluster_states;
        out["largest_wavefunction_entries"] = r.largest_wavefunction_entries;
        out["rectangle_order_cone"] = r.rectangle_order_cone;
        out["observable_from_reference_energy"] = r.observable_from_reference_energy;
        if (r.observable_from_reference_energy)
            out["reference_observable_factor"] = r.reference_observable_factor;
        out["reference_screening"] = {{"certified_clusters", r.certified_reference_clusters},
                                      {"full_diagonal_clusters", r.full_reference_screens}};
        out["forbidden_weight_residual"] = r.forbidden_weight_residual;
        out["worker_threads"] = r.worker_threads;
        out["kernel_batching"] = {{"cluster_limit", r.cluster_batch_limit},
                                  {"nonempty_batches", r.worker_batches},
                                  {"evaluated_kernels", r.batched_kernels},
                                  {"largest_kernel_batch", r.largest_worker_batch}};
        out["phase_timing"] = "worker phase durations are summed; total is wall time";
        out["cluster_kind"] = algorithm == "rectangles" ? "finite rectangles"
                              : algorithm == "sites"    ? "induced site translation classes"
                                                        : "interaction translation classes";
        out["excitation_method"] =
            direct ? "direct isolated pair shell with energy-ordered projective normalization"
            : pairs ? "joint projective transformation of vacuum, singles and unordered pairs"
            : r.rooted_excitations ? "rooted projective transformation, selected local levels"
            : !limits.parity_bloch ? "unitary"
            : limits.projective_bloch
                ? "parity Bloch or projective cluster-additive transformation"
                : "Bloch in invariant odd-parity components; unitary otherwise";
        out["backend"] = kind;
        out["cluster_count"] = r.clusters;
        out["clusters_pruned"] = r.clusters_pruned;
        out["symmetry"] = {{"enabled", limits.use_symmetry},
                           {"candidate_operations", r.symmetry.candidates},
                           {"verified_operations", r.symmetry.operations},
                           {"clusters_reused", r.symmetry.clusters_reused},
                           {"spin_action", "site permutation with spin coordinates held fixed"}};
        out["kernel_cache"] = {{"hits", r.cache.hits},
                               {"misses", r.cache.misses},
                               {"entries", r.cache.entries},
                               {"estimated_bytes", r.cache.bytes}};
        auto graph_counts = [&](const char *pass, const CacheStats &stats) {
            if (stats.hits + stats.misses)
                out["topological_graphs"][pass] = {{"requests", stats.hits + stats.misses},
                                                   {"reused", stats.hits},
                                                   {"solves", stats.misses},
                                                   {"entries", stats.entries},
                                                   {"peak_estimated_bytes", stats.bytes}};
        };
        graph_counts("excitation", r.excitation_graphs);
        graph_counts("rooted", r.rooted_graphs);
        graph_counts("pair", r.pair_graphs);
        out["high_field_graphs"] = r.high_field_graphs;
        out["kernel_cache"]["key_kind"] =
            r.high_field_graphs ? "exact colored high-field graph for ground kernels"
            : algorithm == "sites" && limits.site_graphs && (probes.empty() || r.response_clusters)
                ? "exact colored operator graph, reduced weight"
                : "exact finite-matrix data";
        if (pairs)
            out["symmetry"]["scope"] = "ground/static calculation only, pairs use translations";
        out["compact_states"] = !pairs && !r.rooted_excitations && limits.compact_states &&
                                (probes.empty() || r.response_clusters);
        if (!pairs && r.used_sites && q.enabled && probes.empty())
            out["compact_states"] = r.compact_site_ground;
        if (pairs && !direct &&
            (ref.kind == Reference::Kind::Ising || out["two_particle"]["schema_version"] == 2)) {
            out["compact_states"] = r.certified_reference_clusters > 0;
            out["symmetry"]["enabled"] = false;
            out["symmetry"]["scope"] = "joint pair and vacuum calculation uses translations";
        }
        if (direct) {
            out["compact_states"] = r.certified_reference_clusters > 0;
            out["symmetry"]["scope"] = "isolated pair Hamiltonian and rooted probes";
            out["symmetry"]["enabled"] = symmetry_detail::enabled(limits);
        }
        if (r.shared_response_weights)
            out["shared_response_weights"] = r.shared_response_weights;
        out["rooted_excitation_clusters"] = r.rooted_excitations ? r.response_clusters : 0;
        if (r.response_clusters && !pairs)
            out["symmetry"]["scope"] =
                r.rooted_excitations
                    ? "ground/static observables only; rooted excitations have no symmetry "
                      "reduction"
                    : "Hamiltonian only; rooted response has no symmetry reduction";
        out["physical_lambda"] = 1;
        if (!auxiliary.empty())
            out["auxiliary_field"] = auxiliary;
        out["decomposition"] =
            !auxiliary.empty()
                ? "H0 = Hdiag - A, V = Hoffdiag + A, A = sum_i auxiliary_field[i] "
                  "reference_axes[i].S_i (energy units)"
            : kind == "ising"
                ? "H0 is the full diagonal Hamiltonian in the selected local reference basis; V is "
                  "the off-diagonal remainder"
                : !ref.fields.empty()
                    ? "H0 = -sum_i reference_fields[i].S_i (energy units). V = Hphysical - H0"
                    : "H0 is the sum of complete onsite Hamiltonians; V is the exchange Hamiltonian";
        add("energy", r.energy, "lambda");
        if (q.enabled)
            add("observable", r.expectation, "lambda");
        if (excitations && !direct) {
            out["excitation_convention"] = "one occupied site in a selected local reference level; "
                                           "energies relative to the dressed vacuum; "
                                           "hopping indices label excitation_flavors; momentum in "
                                           "reciprocal lattice coordinates";
            auto flavors = r.flavors.empty() ? excitation_flavors(m) : r.flavors;
            out["excitation_flavors"] = json::array();
            for (std::size_t i = 0; i < flavors.size(); ++i)
                out["excitation_flavors"].push_back({{"index", i},
                                                     {"site_index", flavors[i].basis},
                                                     {"local_level", flavors[i].level}});
            out["hopping"] = json::array();
            for (const auto &[key, coeff] : r.hopping) {
                json values = json::array();
                for (auto z : coeff)
                    values.push_back(complex_number(z));
                out["hopping"].push_back({{"a", key.a},
                                          {"b", key.b},
                                          {"delta", key.displacement},
                                          {"coefficients", values}});
            }
            Real lambda = expansion.value("evaluate_at", Real(1));
            out["bands"] = json::array();
            for (const auto &entry :
                 expansion.value("momenta", json::array({json::array({0, 0, 0})}))) {
                Vec3 k = vec(entry);
                json point = {{"q", entry},
                              {"lambda", lambda},
                              {"energies", excitation_bands(m, r, k, lambda)}};
                if (flavors.size() == 1) {
                    Series band(order);
                    for (const auto &[key, c] : r.hopping) {
                        Real phase = 2 * std::numbers::pi_v<Real> *
                                     (k[0] * key.displacement[0] + k[1] * key.displacement[1] +
                                      k[2] * key.displacement[2]);
                        Complex z = std::exp(Complex(0, phase));
                        for (std::size_t n = 0; n <= order; ++n)
                            band.c[n] += (c[n] * z).real();
                    }
                    point["series"] = encode_series(band, "lambda", "excitation energy");
                }
                out["bands"].push_back(point);
            }
        }
        if (!probes.empty() && !direct) {
            auto &dynamics = out["dynamics"];
            dynamics["convention"] =
                "Q_p(k)=sum_j exp(+i k.r_j) Q_p,j / sqrt(N_sites); S_pq(k,omega)=sum_n "
                "conjugate(a_np) a_nq delta(omega-E_n); no extra 2pi";
            dynamics["scope"] =
                "vacuum-to-one-particle response; elastic and multiparticle contributions excluded";
            dynamics["amplitude_gauge"] = "same projective/Bloch basis as hopping";
            dynamics["evaluation"] =
                "band tensors use evaluated truncated amplitudes; total tensor coefficients are "
                "formal products truncated to known_order";
            dynamics["degeneracy"] =
                "only the summed tensor within a degenerate band group is basis independent";
            dynamics["response_clusters"] = r.response_clusters;
            if (r.response_clusters) {
                dynamics["reuse_response"] = limits.reuse_response;
                dynamics["response_solves"] = r.response_solves;
                dynamics["shared_with_pair_hamiltonian"] = r.response_shared_with_pairs;
                if (r.shared_pair_cache_hits)
                    dynamics["shared_pair_cache_hits"] = r.shared_pair_cache_hits;
            }
            dynamics["worker_threads"] = r.response_clusters ? response_workers : r.worker_threads;
            dynamics["compact_states"] = false;
            dynamics["symmetry_reduction"] = r.response_clusters ? false : limits.use_symmetry;
            dynamics["algorithm"] = r.response_clusters
                                        ? "probe-rooted interaction clusters"
                                        : "onsite response with geometric subtraction";
            dynamics["probe_positions"] =
                "site positions for onsite components; bond midpoints for bond components";
            dynamics["probes"] = json::array();
            for (const auto &probe : r.transitions) {
                json entries = json::array();
                for (const auto &[key, coefficients] : probe.amplitudes) {
                    json values = json::array();
                    for (auto value : coefficients)
                        values.push_back(complex_number(value));
                    entries.push_back({{"a", key.a},
                                       {"b", key.b},
                                       {"delta", key.displacement},
                                       {"coefficients", values}});
                }
                json components = json::array();
                std::size_t count =
                    probe.positions.empty() ? m.atoms.size() : probe.positions.size();
                for (std::size_t i = 0; i < count; ++i) {
                    Vec3 position =
                        probe.positions.empty() ? m.atoms[i].position : probe.positions[i];
                    json component = {{"index", i},
                                      {"position", {position[0], position[1], position[2]}}};
                    if (i < m.atoms.size()) {
                        component["kind"] = "site";
                        component["site_index"] = i;
                    } else {
                        component["kind"] = "bond";
                        component["bond_index"] = i - m.atoms.size();
                    }
                    components.push_back(std::move(component));
                }
                dynamics["probes"].push_back({{"name", probe.name},
                                              {"known_order", order},
                                              {"components", components},
                                              {"transition_amplitudes", entries}});
            }
            dynamics["momenta"] = json::array();
            Real lambda = expansion.value("evaluate_at", Real(1));
            for (const auto &entry :
                 expansion.value("momenta", json::array({json::array({0, 0, 0})}))) {
                auto spectrum = one_particle_spectrum(m, r, vec(entry), lambda);
                json point = {{"q", entry},
                              {"lambda", lambda},
                              {"energies", spectrum.energies},
                              {"band_tensors", json::array()},
                              {"total_tensor_series", json::array()},
                              {"probes", json::array()},
                              {"degenerate_groups", json::array()}};
                for (const auto &matrix : spectrum.band_tensors)
                    point["band_tensors"].push_back(encode_matrix(matrix));
                for (const auto &matrix : spectrum.total_tensor_series)
                    point["total_tensor_series"].push_back(encode_matrix(matrix));
                for (std::size_t p = 0; p < probes.size(); ++p) {
                    std::vector<Real> weights;
                    Series total(order);
                    for (const auto &matrix : spectrum.band_tensors)
                        weights.push_back(checked_real(matrix(p, p), "spectral weight"));
                    for (std::size_t n = 0; n <= order; ++n)
                        total.c[n] = checked_real(spectrum.total_tensor_series[n](p, p),
                                                  "spectral coefficient");
                    std::string series_key = "one_particle_weight_q" +
                                             std::to_string(dynamics["momenta"].size()) + "_probe" +
                                             std::to_string(p);
                    out["series"][series_key] = encode_series(
                        total, "lambda", "one-particle integrated weight per spin site");
                    point["probes"].push_back(
                        {{"name", probes[p].name},
                         {"series_key", series_key},
                         {"band_weights", weights},
                         {"total_weight_series",
                          encode_series(total, "lambda",
                                        "one-particle integrated weight per spin site")}});
                }
                Real scale = 0;
                for (Real energy : spectrum.energies)
                    scale = std::max(scale, std::abs(energy));
                for (std::size_t first = 0; first < spectrum.energies.size();) {
                    std::size_t last = first + 1;
                    Matrix tensor = spectrum.band_tensors[first];
                    std::vector<std::size_t> indices{first};
                    while (last < spectrum.energies.size() &&
                           std::abs(spectrum.energies[last] - spectrum.energies[first]) <=
                               1e-10L * scale) {
                        tensor += spectrum.band_tensors[last];
                        indices.push_back(last++);
                    }
                    point["degenerate_groups"].push_back(
                        {{"bands", indices}, {"summed_tensor", encode_matrix(tensor)}});
                    first = last;
                }
                dynamics["momenta"].push_back(std::move(point));
            }
        }
    } else
        throw std::invalid_argument("unknown expansion kind: " + kind);
    symmetry_output(out, reports, limits);
    return out;
}

static json frequency_json(const json &input, int override_order, Progress progress) {
    const auto &expansion = input.at("expansion");
    const auto &model = input.at("model");
    const auto &section = input.at("frequency_moments");
    const auto limits = input.value("limits", json::object());
    auto keys = [](const json &j, std::initializer_list<std::string_view> allowed) {
        if (!j.is_object())
            throw std::invalid_argument("expected a frequency moment request object");
        for (const auto &[key, value] : j.items())
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
                throw std::invalid_argument("unsupported frequency moment option: " + key);
    };
    keys(input, {"model", "expansion", "limits", "frequency_moments"});
    keys(expansion, {"kind", "order", "arithmetic"});
    keys(section, {"probes"});
    keys(limits, {"max_support_workspace_bytes", "max_local_dimension", "threads"});
    if (expansion.value("arithmetic", "floating") != "floating")
        throw std::invalid_argument("frequency moments require floating arithmetic");
    auto n = override_order < 0 ? expansion.at("order") : json(override_order);
    if (!n.is_number_integer() || n < 0 || n > std::numeric_limits<int>::max())
        throw std::invalid_argument("frequency moment order must be a nonnegative integer");
    if (limits.contains("threads") &&
        (!limits.at("threads").is_number_integer() || limits.at("threads") != 1))
        throw std::invalid_argument("frequency moments use one worker");
    auto bytes = limits.contains("max_support_workspace_bytes")
                     ? limits.at("max_support_workspace_bytes") : json(Limits::default_workspace_bytes);
    if (!bytes.is_number_integer() || bytes <= 0)
        throw std::invalid_argument("max_support_workspace_bytes must be a positive integer");
    const auto &probes = section.at("probes");
    if (!probes.is_array() || probes.empty())
        throw std::invalid_argument("frequency moments require a nonempty array of named probes");
    for (auto &p : probes)
        if (!p.is_object() || !p.contains("name") || !p.at("name").is_string())
            throw std::invalid_argument("frequency moments require named probes");
    const bool local = is_local_model(model);
    FrequencyResult result;
    if (local) {
        result = local_frequency_moments(input, n.get<int>(), bytes.get<std::size_t>(),
                                         std::move(progress));
    } else {
        if (limits.contains("max_local_dimension"))
            throw std::invalid_argument("max_local_dimension requires a local model");
        auto m = parse_model(model);
        std::vector<Observable> ops;
        for (auto &p : probes)
            ops.push_back(thermal_observable(p, m));
        result = frequency_moments(m, n.get<int>(), ops, bytes.get<std::size_t>(), std::move(progress));
    }
    json out = {{"schema_version", 1}, {"software_version", GLC_VERSION},
                {"model", model.value("name", "model")}, {"computed_order", n}, {"input", input},
                {"backend", "frequency_moments"}, {"worker_threads", 1},
                {"series", json::object()}, {"arithmetic", "floating"}};
    if (local)
        out["local_schema"] = true;
    if (result.physical_spins)
        out["sites_per_cell"] = *result.physical_spins;
    auto &data = out["frequency_moments"];
    data = {{"channels", result.channels}, {"components", json::array()}, {"means", json::array()},
            {"covariance", json::array()}, {"strings", result.strings},
            {"translated_strings", result.translated_strings},
            {"peak_workspace_bytes", result.peak_workspace_bytes},
            {"convention", "beta=0, connected <A(0)^dagger ad_H^k B(R)>, ad_H B=[H,B], raw powers k"}};
    auto encode = [](Complex value) {
        if (!std::isfinite(double(value.real())) || !std::isfinite(double(value.imag())))
            throw std::overflow_error("frequency moment outside JSON number range");
        return complex_number(value);
    };
    for (auto &v : result.components)
        data["components"].push_back({{"channel", v.channel}, {"id", v.id},
                                      {"position", {v.position[0], v.position[1], v.position[2]}}});
    for (auto z : result.means)
        data["means"].push_back(encode(z));
    for (auto &[key, row] : result.connected) {
        auto &r = data["covariance"].emplace_back(json{{"a", key.a}, {"b", key.b},
                                    {"delta", key.displacement}, {"coefficients", json::array()}});
        for (auto z : row)
            r["coefficients"].push_back(encode(z));
    }
    return out;
}

#ifndef GLC_QUAD
LocalProbe nlce_bond_probe(const json &q, const json &model) {
    auto m = parse_model(model);
    auto op = thermal_observable(q, m);
    LocalProbe out;
    out.name = op.name;
    for (int id : q.at("bond_indices").get<std::vector<int>>()) {
        const auto &link = m.bonds.at(id);
        int a = link.a, b = link.b, da = m.atoms[a].twice_spin + 1, db = m.atoms[b].twice_spin + 1;
        const Matrix &v = op.bonds[id];
        FactoredOperator f;
        f.sites = {{{}, a}, {link.displacement, b}};
        for (int i = 0; i < da; ++i)
            for (int j = 0; j < da; ++j) {
                Matrix left = Matrix::Zero(da, da), right(db, db);
                left(i, j) = 1;
                for (int u = 0; u < db; ++u)
                    for (int w = 0; w < db; ++w)
                        right(u, w) = v(i + da * u, j + da * w);
                f.factors.push_back({1, std::move(left), std::move(right)});
            }
        Vec3 pos = m.atoms[a].position + m.atoms[b].position;
        for (int k = 0; k < 3; ++k)
            pos[k] += link.displacement[k];
        out.components.push_back({std::move(f), pos / 2, "bond_" + std::to_string(id)});
    }
    return out;
}
#endif
json run_json(const json &input, int override_order, Progress progress) {
    if (input.at("expansion").at("kind") == "nlce") {
#ifndef GLC_QUAD
        return nlce_json(input, override_order, std::move(progress), GLC_VERSION);
#else
        throw std::invalid_argument("NLCE requires floating arithmetic");
#endif
    }
    if (input.contains("time_correlations"))
        throw std::invalid_argument("time correlations require thermal NLCE");
#ifndef GLC_QUAD
    if (input.at("expansion").value("arithmetic", "floating") == "quad") {
        json patch = json::object();
        if (override_order >= 0)
            patch["expansion"]["order"] = override_order;
        return json::parse(quad_json("run", input.dump(), patch.dump(), std::move(progress)));
    }
#endif
    if (input.at("model").contains("classical_schema"))
        return classical_json(input, override_order, std::move(progress));
    if (input.at("expansion").at("kind") == "frequency_moments")
        return frequency_json(input, override_order, std::move(progress));
    return calculate(input, override_order, std::move(progress), false);
}

json coupled_json(json input, Progress progress) {
    auto &e = input.at("expansion");
    if ((e.at("kind") != "high_field" && e.at("kind") != "ising" &&
         e.at("kind") != "local_product") ||
        !e.value("two_particle", false) || e.contains("isolated_pair") ||
        e.value("arithmetic", "floating") != "floating" ||
        e.value("algorithm", "clusters") != "clusters" || input.contains("observable") ||
        input.contains("observables") || has_static_request(input) ||
        input.value("symmetry", json::object()).value("enabled", false))
        throw std::invalid_argument("experimental coupled spectra require floating high_field, ising or "
                                    "local_product clusters, translations and dynamic probes only");
    if (e.contains("momenta") || e.contains("evaluate_at"))
        throw std::invalid_argument("evaluate coupled spectra on the saved result");
    if (e.at("kind") == "ising")
        e["algorithm"] = "clusters";
    // Prevent evaluating decoupled bands or strengths in this gauge.
    e["momenta"] = json::array();
    auto out = calculate(input, -1, std::move(progress), false, true);
    out["experimental"] = "coupled_v1";
    out["coupled"] = std::move(out.at("two_particle"));
    out.erase("two_particle");
    out["asymptotic_hopping"] = std::move(out.at("hopping"));
    out.erase("hopping");
    out.erase("bands");
    out["input"]["expansion"].erase("momenta");
    out["input"]["expansion"]["kind"] = "experimental_coupled_" + e.at("kind").get<std::string>();
    out["excitation_convention"] =
        "centered polar singles and pairs, relative to the dressed vacuum";
    out["excitation_method"] = "joint spectral projection and centered polar rotation";
    out["coupled"]["normalization"] =
        out.contains("sites_per_cell") ? "per physical spin" : "per translation cell";
    if (out.contains("dynamics")) {
        auto &d = out["dynamics"];
        d["amplitude_gauge"] = "centered_polar";
        d["normalization"] = out["coupled"]["normalization"];
        d["scope"] = "coherent vacuum to joint one- and two-particle subspace, no elastic term";
        d["convention"] = "amplitudes in the same basis as the coupled Hamiltonian";
        d["evaluation"] = "diagonalize the evaluated joint Hamiltonian with evaluated sources";
    }
    return out;
}

json thermal_covariance_json(const json &input) {
    if (input.at("expansion").at("kind") != "high_temperature" || !input.contains("static_structure"))
        throw std::invalid_argument("thermal covariance requires a static_structure request");
    if (input.at("model").contains("classical_schema"))
        return classical_json(input, -1, {}, false, true);
    return calculate(input, -1, {}, true);
}

json internal_symmetry_json(const json &input) {
    check_expansion_request(input);
    if (input.at("expansion").at("kind") != "local_product")
        throw std::invalid_argument("internal_symmetry requires ordinary local_product");
    return run_local_json(input, -1, {}, GLC_VERSION, false, false, false, true);
}

json symmetry_json(const json &input) {
    if (input.at("model").contains("classical_schema")) {
        auto cfg = input;
        cfg["symmetry"]["enabled"] = true;
        auto report = classical_json(cfg, -1, {}, true).at("symmetry");
        auto main = report;
        main.erase("passes");
        report["passes"]["thermal"] = std::move(main);
        return report;
    }
    const auto auxiliary = check_expansion_request(input);
    if (input.value("expansion", json::object()).value("arithmetic", "floating") != "floating")
        throw std::invalid_argument("use run for exact symmetry verification");
    if (input.at("expansion").at("kind") == "local_product" || is_local_model(input.at("model")))
        return run_local_json(input, -1, {}, GLC_VERSION, true);
    Model m = parse_model(input.at("model"), compact_spin_input(input));
    const auto &expansion = input.at("expansion");
    std::string kind = expansion.at("kind");
    const auto options = input.value("limits", json::object());
    const bool sites = expansion.value(
        "algorithm", energy_sites(input) || !auxiliary.empty() ? "sites" : "clusters") == "sites";
    const auto ref = parse_reference(expansion, m, auxiliary);
    const int n = expansion.value("order", 4);
    const bool bounded = options.value("site_level_bound", false) ||
        (sites && energy_sites(input) && !options.contains("site_level_bound") &&
         options.value("site_graphs", true) && options.value("compact_states", true) &&
         options.value("reference_certificate", true) && n >= 0 &&
         std::any_of(m.atoms.begin(), m.atoms.end(), [n](const Atom &a) {
             return site_level_cap(a.twice_spin, n, false) < a.twice_spin;
         }) && bounded_vacuum_supported(m, ref));
    if (bounded && (!sites || (kind != "ising" && !energy_sites(input)) ||
                    input.contains("observable") || input.contains("dynamics")))
        throw std::invalid_argument("site_level_bound needs Ising or reference_fields sites without probes");
    Model indexing;
    auto q = parse_observable(input, m);
    std::vector<ParticleFrame> grading;
    if (kind == "high_field" && (expansion.value("two_particle", false) || expansion.contains("isolated_pair")))
        grading = resolve_particle_grading(m, parse_numbers(expansion, m), ref);
    auto prepare = [&](const Observable &op) {
        return prepare_pair_operators(m, op, ref, grading);
    };
    Prepared p;
    if (kind == "high_temperature")
        p = prepare_high_temperature(m, q);
    else if (kind == "high_field" || kind == "ising") {
        if (bounded) {
            const int order = expansion.value("order", 4);
            if (order < 0)
                throw std::invalid_argument("order must be nonnegative");
            const bool excited = expansion.value("excitations", false) ||
                                 expansion.contains("excitation_levels");
            p = bounded_spin_sites(m, ref, order, excited, indexing);
        } else
            p = prepare(q);
    } else
        throw std::invalid_argument("unknown expansion kind");
    if (sites && (kind == "ising" || kind == "high_field"))
        center_site_perturbation(p);
    const auto &settings = input.value("symmetry", json::object());
    if (input.contains("observables")) {
        Limits l;
        json reports;
        parse_symmetry(input, l, reports, true);
        thermal_response(m, thermal_observables(input, m), 2, l);
        return inspection(reports);
    }
    if (extended_symmetry(input)) {
        Limits l;
        json reports;
        parse_symmetry(input, l, reports, true);
        if (expansion.value("algorithm", "clusters") == "rectangles")
            throw std::invalid_argument("combined symmetry unavailable for rectangles");
        std::vector<Prepared> probes;
        if (input.contains("dynamics"))
            for (auto &entry : input.at("dynamics").at("probes"))
                probes.push_back(prepare(parse_observable(json{{"observable", entry}}, m)));
        ExcitationSpace space;
        if (expansion.contains("excitation_levels")) {
            auto &v = expansion.at("excitation_levels");
            if (v == "all")
                space = all_local_excitations(m);
            else
                space.levels = v.get<std::vector<std::vector<int>>>();
        }
        bool pairs = expansion.value("two_particle", false) || expansion.contains("isolated_pair");
        bool excited = expansion.value("excitations", false) || pairs || !probes.empty() ||
                       !space.levels.empty();
        if (kind == "high_temperature" && excited)
            throw std::invalid_argument("thermal symmetry cannot use excitation sectors");
        auto limits = input.value("limits", json::object());
        l.site_clusters = sites;
        l.site_graphs = limits.value("site_graphs", true);
        l.reuse_response = limits.value("reuse_response", true);
        bool multiple = std::any_of(space.levels.begin(), space.levels.end(),
                                    [](const auto &s) { return s != std::vector<int>{1}; });
        bool bond = false;
        for (auto &probe : probes)
            for (auto &b : probe.q_bonds)
                bond |= !b.isZero(0);
        if (pairs || multiple || bond) {
            auto physical = prepare({});
            bool higher = pairs && std::any_of(m.atoms.begin(), m.atoms.end(),
                                               [](auto &a) { return a.twice_spin > 1; });
            if (!higher)
                symmetry_detail::spin_plan(p, l,
                                           l.site_clusters && l.site_graphs ? "sites" : "ground",
                                           !multiple && !pairs);
            bool extra = higher && q.enabled &&
                         (p.ising || !l.reference_observable_identity ||
                          !affine_reference_observable(m, q, ref));
            if (extra)
                probes.push_back(p);
            if (pairs && !l.reuse_response)
                symmetry_detail::spin_plan(physical, l, "pair", true, {}, space, true);
            if (l.reuse_response || !pairs || !probes.empty())
                symmetry_detail::spin_plan(physical, l,
                                           pairs && l.reuse_response ? "pair" : "rooted", true,
                                           probes, space, pairs, extra);
        } else
            symmetry_detail::spin_plan(p, l,
                                       kind == "high_temperature" ? "thermal"
                                       : l.site_clusters && l.site_graphs && probes.empty()
                                           ? "sites"
                                           : "ground",
                                       excited, probes, space);
        json scratch;
        run_static_json<Observable>(
            scratch, input, l, int(m.atoms.size()),
            [&](const json &part) {
                auto op = parse_observable(json{{"observable", part}}, m);
                op.name = part.value("name", op.name);
                return op;
            },
            [&](const StaticRequest<Observable> &req) {
                if (kind == "high_temperature")
                    return thermal_covariance(m, expansion.value("order", 4), req);
                return static_response(m, ref, expansion.value("order", 4), req);
            });
        return inspection(reports);
    }
    auto info = infer_permutation_symmetries(p, settings.value("geometry_tolerance", 1e-6L),
                                             settings.value("tensor_tolerance", 1e-12L));
    if (input.contains("dynamics")) {
        if (kind == "high_temperature")
            throw std::invalid_argument("dynamical probes require a zero-temperature expansion");
        std::vector<Prepared> probes;
        for (const auto &entry : input.at("dynamics").at("probes")) {
            auto probe = parse_observable(json{{"observable", entry}}, m);
            probes.push_back(prepare(probe));
        }
        restrict_to_local_probes(info, probes, settings.value("tensor_tolerance", 1e-12L));
    }
    json output = {{"backend", "spglib"},
                   {"candidate_operations", info.candidates},
                   {"verified_operations", info.operations.size()},
                   {"rejected", info.rejected},
                   {"spin_action", "site permutation with spin coordinates held fixed"},
                   {"operations", json::array()}};
    for (const auto &op : info.operations)
        output["operations"].push_back(
            {{"rotation", op.rotation},
             {"translation",
              std::vector<Real>{op.translation[0], op.translation[1], op.translation[2]}},
             {"basis_map", op.basis_map},
             {"basis_shift", op.basis_shift}});
    return output;
}
static int saved_index(const json &value);
static GroundResult restore_excitation(const json &saved, const Model &model, int order,
                                       bool coupled = false) {
    GroundResult result;
    result.energy = Series(order);
    if(saved.contains("local_schema"))
        result.normalization_sites=saved.at("physical_spins_per_cell").is_null()?1:saved.at("physical_spins_per_cell").get<int>();
    if(result.normalization_sites<0) throw std::invalid_argument("invalid spectrum normalization");
    for (const auto &entry : saved.value("excitation_flavors", json::array())) {
        ExcitationFlavor flavor{saved_index(entry.at("site_index")),
                                saved_index(entry.at("local_level"))};
        if (flavor.basis < 0 || flavor.basis >= int(model.atoms.size()) || flavor.level < 1 ||
            flavor.level >= (saved.contains("local_schema") ? saved.at("local_frames").at(flavor.basis).at("dimension").get<int>() : model.atoms[flavor.basis].twice_spin+1))
            throw std::invalid_argument("invalid saved excitation flavor");
        result.flavors.push_back(flavor);
    }
    if(saved.contains("local_schema")) {
        std::size_t i=0;
        for(int a=0;a<int(model.atoms.size());++a)
            for(const auto &level:saved.at("local_frames").at(a).at("retained")){
                if(i>=result.flavors.size() || result.flavors[i].basis!=a || result.flavors[i].level!=level.get<int>() ||
                    saved.at("excitation_flavors").at(i).at("index")!=i) throw std::invalid_argument("saved local flavor mismatch");
                ++i;
            }
        if(!i || i!=result.flavors.size())throw std::invalid_argument("saved local flavor count mismatch");
    }
    if (result.flavors.empty())
        result.flavors = excitation_flavors(model);
    auto read_entries = [&](const json &entries, int columns) {
        std::map<HoppingKey, std::vector<Complex>> output;
        for (const auto &entry : entries) {
            HoppingKey key;
            key.a = saved_index(entry.at("a"));
            key.b = saved_index(entry.at("b"));
            const auto &delta = entry.at("delta");
            if (delta.size() != 3 || key.a < 0 || key.a >= int(result.flavors.size()) ||
                key.b < 0 || key.b >= columns)
                throw std::invalid_argument("invalid saved hopping or amplitude index");
            for (int j = 0; j < 3; ++j) {
                if (!delta[j].is_number_integer())
                    throw std::invalid_argument("saved translations must be integers");
                key.displacement[j] = saved_index(delta[j]);
            }
            const auto &coefficients = entry.at("coefficients");
            if (saved.contains("local_schema") &&
                (!coefficients.is_array() || int(coefficients.size()) != saved_index(saved.at("computed_order"))+1))
                throw std::invalid_argument("inconsistent saved local order");
            if (int(coefficients.size()) <= order)
                throw std::invalid_argument("saved coefficients are shorter than known_order");
            std::vector<Complex> values;
            for (int n = 0; n <= order; ++n) {
                const auto &pair = coefficients[n];
                if (!pair.is_array() || pair.size() != 2)
                    throw std::invalid_argument(
                        "saved complex coefficient must be [real, imaginary]");
                Real re = pair[0].get<Real>(), im = pair[1].get<Real>();
                if (!std::isfinite(re) || !std::isfinite(im))
                    throw std::invalid_argument("nonfinite saved coefficient");
                values.emplace_back(re, im);
            }
            if (!output.emplace(key, std::move(values)).second)
                throw std::invalid_argument("duplicate saved hopping or amplitude entry");
        }
        return output;
    };
    result.hopping =
        read_entries(saved.at(coupled ? "asymptotic_hopping" : "hopping"), result.flavors.size());
    if (saved.contains("dynamics"))
        for (const auto &entry : saved.at("dynamics").at("probes")) {
            TransitionSeries probe;
            probe.name = entry.at("name").get<std::string>();
            for (const auto &component : entry.at("components")) {
                if (saved.contains("local_schema")) {
                    int site = saved_index(component.at("site_index"));
                    if (site<0 || site>=int(model.atoms.size()) ||
                        saved_index(component.at("index"))!=int(probe.positions.size()) ||
                        entry.at("known_order")!=saved.at("computed_order"))
                        throw std::invalid_argument("invalid saved local probe component");
                }
                probe.positions.push_back(vec(component.at("position")));
            }
            probe.amplitudes =
                read_entries(entry.at("transition_amplitudes"), probe.positions.size());
            result.transitions.push_back(std::move(probe));
        }
    return result;
}

static int saved_index(const json &value) {
    if (!value.is_number_integer() || value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max())
        throw std::invalid_argument("pair index must be an integer in range");
    return value.get<int>();
}

static Cell saved_cell(const json &value) {
    if (!value.is_array() || value.size() != 3)
        throw std::invalid_argument("pair displacement needs three integers");
    return {saved_index(value[0]), saved_index(value[1]), saved_index(value[2])};
}

static PairResult restore_pairs(const json &saved, const Model &model, bool coupled = false) {
    const char *block = coupled ? "coupled" : "two_particle";
    const bool local=saved.contains("local_schema");
    if (!saved.contains(block) || saved.contains("coefficient_encoding") ||
        saved.at("backend") !=
            (local ? "local_product" : saved.at(block).value("reference", "high_field")))
        throw std::invalid_argument(
            "pair spectrum requires a saved numerical two_particle result");
    if (!local && saved.at("backend") != "high_field" && saved.at("backend") != "ising")
        throw std::invalid_argument("unknown saved spin pair reference");
    const auto &p = saved.at(block);
    int n = saved_index(saved.at("computed_order"));
    bool higher = std::any_of(model.atoms.begin(), model.atoms.end(),
                              [](const Atom &a) { return a.twice_spin > 1; });
    if (n < 0 || n > 20 || saved_index(p.at("known_order")) != n ||
        p.at("schema_version") != (local    ? 3
                                   : higher ? 2
                                            : 1) ||
        p.at("gauge") != (coupled ? "centered_polar" : "PCAT") ||
        p.at("statistics") != (local    ? "flavored_hard_core"
                               : higher ? "normalized_spin_deviations"
                                        : "unordered_hard_core") ||
        p.at("variable") != "lambda" || !p.at("pair_types").is_array() ||
        !p.at("interaction").is_array())
        throw std::invalid_argument("inconsistent saved two-particle metadata");
    PairResult r;
    r.pairs.order = n;
    r.pairs.double_occupancy = higher;
    r.ground = restore_excitation(saved, model, n, coupled);
    r.pairs.flavored_hard_core=local;
    const pair_detail::Layout layout(model,r);
    if(!local) {
    if (r.ground.flavors.size() != model.atoms.size() ||
        saved.at("excitation_flavors").size() != model.atoms.size())
        throw std::invalid_argument("invalid pair excitation flavor count");
    for (std::size_t i = 0; i < r.ground.flavors.size(); ++i)
        if (r.ground.flavors[i].basis != int(i) || r.ground.flavors[i].level != 1 ||
            saved_index(saved.at("excitation_flavors")[i].at("index")) != int(i))
            throw std::invalid_argument("invalid pair excitation flavors");
    }
    std::vector<PairType> types;
    std::set<PairType> seen;
    for (const auto &entry : p.at("pair_types")) {
        PairType t{saved_index(entry.at("a")), saved_index(entry.at("b")),
                   saved_cell(entry.at("relative"))};
        if (!valid_pair_type(layout, t) || !seen.insert(t).second)
            throw std::invalid_argument("invalid or duplicate saved pair type");
        types.push_back(t);
    }
    auto coefficients = [&](const json &entry) {
        const auto &coeff = entry.at("coefficients");
        if (!coeff.is_array() || int(coeff.size()) != n + 1)
            throw std::invalid_argument("invalid pair coefficient count");
        std::vector<Complex> values;
        for (const auto &z : coeff) {
            if (!z.is_array() || z.size() != 2 || !z[0].is_number() || !z[1].is_number())
                throw std::invalid_argument("expected a complex pair coefficient");
            values.emplace_back(z[0].get<Real>(), z[1].get<Real>());
        }
        return values;
    };
    if (coupled) {
        if (saved.at("experimental") != "coupled_v1" || !p.at("single_block").is_array() ||
            !p.at("conversion").is_array())
            throw std::invalid_argument("invalid experimental coupled result");
        auto &joint = r.pairs.coupled.emplace();
        const int count = layout.atoms.size();
        for (const auto &entry : p.at("single_block")) {
            HoppingKey key{saved_index(entry.at("a")), saved_index(entry.at("b")),
                           saved_cell(entry.at("delta"))};
            if (key.a < 0 || key.b < 0 || key.a >= count || key.b >= count ||
                !joint.single.emplace(key, coefficients(entry)).second)
                throw std::invalid_argument("invalid coupled single block");
        }
        for (const auto &entry : p.at("conversion")) {
            int a = saved_index(entry.at("row")), b = saved_index(entry.at("single"));
            if (a < 0 || a >= int(types.size()) || b < 0 || b >= count ||
                !joint.conversion
                     .emplace(ConversionKey{types[a], b, saved_cell(entry.at("displacement"))},
                              coefficients(entry))
                     .second)
                throw std::invalid_argument("invalid coupled conversion");
        }
    }
    for (const auto &entry : p.at("interaction")) {
        int a = saved_index(entry.at("row")), b = saved_index(entry.at("column"));
        if (a < 0 || b < 0 || a >= int(types.size()) || b >= int(types.size()))
            throw std::invalid_argument("invalid pair type index");
        PairKey key{types[a], types[b], saved_cell(entry.at("displacement"))};
        if (!r.pairs.coefficients.emplace(key, coefficients(entry)).second)
            throw std::invalid_argument("duplicate pair interaction");
    }
    if (p.contains("probes") || !r.ground.transitions.empty()) {
        const auto &probes = p.at("probes");
        if (!probes.is_array() || probes.empty() || probes.size() != r.ground.transitions.size())
            throw std::invalid_argument("inconsistent saved pair probes");
        r.pairs.transitions.resize(probes.size());
        for (std::size_t j = 0; j < probes.size(); ++j) {
            const auto &one = r.ground.transitions[j];
            const auto &entries = probes[j].at("transition_amplitudes");
            if (one.name != probes[j].at("name").get<std::string>() || !entries.is_array() ||
                (!local && one.positions.size() != model.atoms.size() + model.bonds.size()))
                throw std::invalid_argument("invalid pair probe metadata");
            for (const auto &entry : entries) {
                int a = saved_index(entry.at("row")), c = saved_index(entry.at("component"));
                if (a < 0 || a >= int(types.size()) || c < 0 || c >= int(one.positions.size()))
                    throw std::invalid_argument("invalid pair transition index");
                PairTransitionKey key{types[a], c, saved_cell(entry.at("displacement"))};
                if (!r.pairs.transitions[j].emplace(key, coefficients(entry)).second)
                    throw std::invalid_argument("duplicate pair transition");
            }
        }
    }
    return r;
}

json pair_weight_series_json(const json &saved, const json &momenta) {
    if (!momenta.is_array() || momenta.empty())
        throw std::invalid_argument("pair weights require a nonempty momentum list");
    auto model = saved.contains("local_schema") ? local_geometry(saved)
                                                : parse_model(saved.at("input").at("model"));
    auto r = restore_pairs(saved, model);
    json points = json::array(), probes = json::array();
    for (const auto &probe : r.ground.transitions)
        probes.push_back(probe.name);
    for (const auto &entry : momenta) {
        const auto tensor = pair_weight_series(model, r, vec(entry), true);
        points.push_back({{"q", entry},
                          {"variable", "lambda"},
                          {"amplitude_order", r.pairs.order},
                          {"known_order", tensor.size() - 1},
                          {"probes", probes},
                          {"total_tensor_series", encode_matrices(tensor)}});
    }
    return points;
}

json pair_bound_series_json(const json &saved, const json &momenta, PairSeriesOptions options) {
    if (!momenta.is_array() || momenta.empty())
        throw std::invalid_argument("pair series requires a nonempty momentum list");
    auto model = saved.contains("local_schema")?local_geometry(saved):parse_model(saved.at("input").at("model"));
    auto r = restore_pairs(saved, model);
    json points = json::array(), probes = json::array();
    for (const auto &probe : r.ground.transitions)
        probes.push_back(probe.name);
    for (const auto &entry : momenta) {
        auto s = pair_bound_series(model, r, vec(entry), options);
        json shells = json::array();
        bool resolved = false;
        for (const auto &shell : s.shells) {
            json poles = json::array(), rejected = json::array();
            for (const auto &x : shell.rejected)
                rejected.push_back({{"splitting", x.splitting}, {"reason", x.reason}});
            for (const auto &p : shell.poles) {
                resolved = true;
                poles.push_back({{"status", p.status}, {"energy", p.energy},
                                 {"multiplicity",p.multiplicity},{"splitting_order",p.splitting_order},
                                 {"vector_order",p.vector_order},
                                 {"isolation", p.isolation}, {"cutoff_error", p.cutoff_error},
                                 {"leakage", p.leakage}});
                if (!p.tensor.empty()) {
                    poles.back()["amplitude_order"] = p.amplitude_order;
                    poles.back()["tensor_order"] = p.tensor.size() - 1;
                    poles.back()["tensor"] = encode_matrices(p.tensor);
                }
            }
            shells.push_back({{"bare_energy", shell.bare_energy}, {"continuum", shell.continuum},
                              {"enclosure", shell.enclosure}, {"poles", std::move(poles)},
                              {"rejected", std::move(rejected)}});
        }
        points.push_back({{"q", entry}, {"order", s.order}, {"variable", "lambda"},
                          {"relative_parity",options.relative_parity},
                          {"relative_axis",options.relative_axis},
                          {"flavor_exchange",options.flavor_exchange},
                          {"splitting_order", s.splitting_order}, {"cutoff", s.cutoff},
                          {"cutoff_history", s.cutoff_history}, {"cutoff_limited", s.cutoff_limited},
                          {"comparison_cutoff", s.comparison_cutoff}, {"mesh", s.mesh},
                          {"tolerance", s.tolerance}, {"probes", probes},
                          {"status", resolved ? "resolved" : !s.shells.empty() ?
                              "no_resolved_pole" : "no_splitting"},
                          {"shells", std::move(shells)}});
    }
    return points;
}

static json spectrum_points(const json &saved, const json &momenta, Real lambda,
                            PairSpectrumOptions options, bool coupled) {
    if (!momenta.is_array() || momenta.empty())
        throw std::invalid_argument("pair spectrum requires a nonempty momentum list");
    auto model = saved.contains("local_schema")?local_geometry(saved):parse_model(saved.at("input").at("model"));
    auto r = restore_pairs(saved, model, coupled);
    json points = json::array();
    for (const auto &entry : momenta) {
        auto s = pair_spectrum(model, r, vec(entry), lambda, options);
        json candidates = json::array();
        for (const auto &c : s.candidates) {
            candidates.push_back(
                {{"energy", c.energy},
                 {"box_index", c.box_index},
                 {"location", c.location},
                 {"status", c.status},
                 {"edge_distance", c.edge_distance},
                 {"residual", c.residual},
                 {"leakage", c.leakage},
                 {"boundary_probability", c.boundary_probability},
                 {"cutoff_shift", c.cutoff_shift ? json(*c.cutoff_shift) : json(nullptr)}});
        }
        points.push_back({{"q", entry},
                          {"lambda", lambda},
                          {"order", s.order},
                          {"cutoff", s.cutoff},
                          {"comparison_cutoff", s.comparison_cutoff},
                          {"mesh", s.mesh},
                          {"mesh_change", s.mesh_change},
                          {"continuum", s.continuum},
                          {"enclosure", s.enclosure},
                          {"box_energies", s.box_energies},
                          {"candidates", std::move(candidates)}});
        if (s.response) {
            const auto &response = *s.response;
            auto &d = points.back()["response"];
            d["probes"] = json::array();
            for (const auto &probe : r.ground.transitions)
                d["probes"].push_back(probe.name);
            d["total_tensor"] = encode_matrix(response.total_tensor);
            d["total_tensor_series"] = encode_matrices(response.total_tensor_series);
            d["sum_rule_residual"] = response.sum_rule_residual;
            d["groups"] = json::array();
            for (const auto &g : response.groups)
                d["groups"].push_back({{"first", g.first},
                                       {"multiplicity", g.multiplicity},
                                       {"energy", g.energy},
                                       {"tensor", encode_matrix(g.tensor)}});
            if (!options.frequencies.empty()) {
                d["frequencies"] = options.frequencies;
                d["eta"] = options.eta;
                d["broadening"] = "Lorentzian HWHM, open relative box";
                d["structure_factor"] = encode_matrices(response.structure_factor);
            }
        }
    }
    return points;
}

json pair_spectrum_json(const json &saved, const json &momenta, Real lambda,
                        PairSpectrumOptions options) {
    return spectrum_points(saved, momenta, lambda, options, false);
}

json coupled_spectrum_json(const json &saved, const json &momenta, Real lambda,
                           PairSpectrumOptions options) {
    return spectrum_points(saved, momenta, lambda, options, true);
}

json band_branches_json(const json &saved,const json &momenta,const json &direction,int order) {
    int known=saved_index(saved.at("computed_order"));
    // Onsite hopping through N uses floor((N+2)/2) active sites.
    const int max_order = saved.value("site_onsite_bound", false)
                              ? int(2 * max_induced_sites - 1) : 32;
    if(saved.contains("coefficient_encoding") || !momenta.is_array() || momenta.empty() || order < -1 || order>known || known<0 || known>max_order)
        throw std::invalid_argument("band series requires numerical hopping, momenta and a valid order");
    if(order<0)order=known;
    auto model = saved.contains("local_schema") ? local_geometry(saved) :
        parse_model(saved.at("input").at("model"), saved.contains("site_level_bound"));
    auto ground=restore_excitation(saved,model,order);
    std::optional<Vec3> u;
    if(!direction.is_null())u=vec(direction);
    json points=json::array();
    for(const auto &q:momenta){
        json bands=json::array();
        for(const auto &b:band_branches(model,ground,vec(q),u)){
            json entry={{"energy",b.energy.c},{"multiplicity",b.multiplicity},
                {"splitting_order",b.splitting_order<0?json(nullptr):json(b.splitting_order)}};
            if(u) {
                entry["derivative_status"]=b.curvature?"resolved":"unresolved_crossing";
                if(b.curvature){entry["slope"]=b.slope->c;entry["curvature"]=b.curvature->c;}
            }
            bands.push_back(entry);
        }
        points.push_back({{"q",q},{"known_order",order},{"branches",bands},{"direction",direction},
            {"convention","ordinary lambda coefficients at q + t direction in reciprocal lattice units; curvature is d2E/dt2"}});
    }
    return points;
}

json spectrum_json(const json &saved, const json &momenta, Real lambda, int truncate_order) {
    if (saved.contains("coefficient_encoding"))
        throw std::invalid_argument("exact spectrum unavailable");
    if (!std::isfinite(lambda))
        throw std::invalid_argument("lambda must be finite");
    if (truncate_order < -1)
        throw std::invalid_argument("truncation order must be nonnegative");
    Model model = saved.contains("local_schema") ? local_geometry(saved) :
        parse_model(saved.at("input").at("model"), saved.contains("site_level_bound"));
    int known = saved.at("computed_order").get<int>();
    int order = truncate_order < 0 ? known : truncate_order;
    if (order < 0 || order > known)
        throw std::invalid_argument("truncation exceeds the saved known order");
    auto result = restore_excitation(saved, model, order);
    if (!momenta.is_array() || momenta.empty())
        throw std::invalid_argument(
            "momenta must be a nonempty list of reciprocal-coordinate vectors");
    json points = json::array();
    for (const auto &entry : momenta) {
        Vec3 k = vec(entry);
        if (!k.allFinite())
            throw std::invalid_argument("momentum must be finite");
        json point = {{"q", entry},
                      {"lambda", lambda},
                      {"known_order", order},
                      {"energies", excitation_bands(model, result, k, lambda)}};
        if (result.flavors.size() == 1) {
            Series band(order);
            for (const auto &[key, coefficients] : result.hopping) {
                Real phase = 0;
                for (int j = 0; j < 3; ++j)
                    phase += k[j] * key.displacement[j];
                Complex z = std::exp(Complex(0, 2 * std::numbers::pi_v<Real> * phase));
                for (int n = 0; n <= order; ++n)
                    band.c[n] += (coefficients[n] * z).real();
            }
            point["series"] = encode_series(band, "lambda", "excitation energy");
        }
        if (!result.transitions.empty()) {
            auto response = one_particle_spectrum(model, result, k, lambda);
            point["band_tensors"] = json::array();
            point["total_tensor_series"] = json::array();
            point["probes"] = json::array();
            point["degenerate_groups"] = json::array();
            for (const auto &matrix : response.band_tensors)
                point["band_tensors"].push_back(encode_matrix(matrix));
            for (const auto &matrix : response.total_tensor_series)
                point["total_tensor_series"].push_back(encode_matrix(matrix));
            for (std::size_t p = 0; p < result.transitions.size(); ++p) {
                std::vector<Real> weights;
                Series total(order);
                for (const auto &matrix : response.band_tensors)
                    weights.push_back(checked_real(matrix(p, p), "spectral weight"));
                for (int n = 0; n <= order; ++n)
                    total.c[n] =
                        checked_real(response.total_tensor_series[n](p, p), "spectral coefficient");
                point["probes"].push_back(
                    {{"name", result.transitions[p].name},
                     {"band_weights", weights},
                     {"total_weight_series",
                      encode_series(total, "lambda",
                                    saved.contains("local_schema") && saved.at("physical_spins_per_cell").is_null()?"one-particle integrated weight per translation cell":"one-particle integrated weight per spin site")}});
            }
            Real scale = 0;
            for (Real energy : response.energies)
                scale = std::max(scale, std::abs(energy));
            for (std::size_t first = 0; first < response.energies.size();) {
                std::size_t last = first + 1;
                Matrix tensor = response.band_tensors[first];
                std::vector<std::size_t> indices{first};
                while (last < response.energies.size() &&
                       std::abs(response.energies[last] - response.energies[first]) <=
                           1e-10L * scale) {
                    tensor += response.band_tensors[last];
                    indices.push_back(last++);
                }
                point["degenerate_groups"].push_back(
                    {{"bands", indices}, {"summed_tensor", encode_matrix(tensor)}});
                first = last;
            }
        }
        points.push_back(std::move(point));
    }
    return points;
}

json ida_table_json(const Series &series, Real at, int degree, const std::string &name) {
    if (degree < 1 || degree > 12)
        throw std::invalid_argument("IDA maximum degree must be 1..12");
    if (!std::isfinite(at))
        throw std::invalid_argument("evaluation point must be finite");
    if (series.c.size() < 4)
        throw std::invalid_argument("IDA table requires at least four coefficients");
    json output = {{"series", name},
                   {"evaluation_point", at},
                   {"equation", "P f' + Q f = R; P(0)=1"},
                   {"approximants", json::array()}};
    for (int m = 1; m <= degree; ++m)
        for (int n = 0; n <= degree; ++n) {
            int l = int(series.order()) - 2 - m - n;
            if (l < 0 || l > degree || std::max({m, n, l}) - std::min({m, n, l}) > 2)
                continue;
            json entry = {{"p_degree", m}, {"q_degree", n}, {"r_degree", l}};
            try {
                auto approximation = differential_approximant(series, m, n, l);
                entry["p"] = approximation.p;
                entry["q"] = approximation.q;
                entry["r"] = approximation.r;
                entry["reciprocal_condition"] = approximation.reciprocal_condition;
                entry["singularities"] = json::array();
                for (auto root : approximation.singularities)
                    entry["singularities"].push_back({root.real(), root.imag()});
                if (approximation.reciprocal_condition < 1e-12L)
                    throw std::runtime_error("ill-conditioned differential approximant");
                entry["value"] = approximation.evaluate_double(at);
                entry["status"] = "accepted";
            } catch (const std::exception &error) {
                entry["status"] = "rejected";
                entry["reason"] = error.what();
            }
            output["approximants"].push_back(std::move(entry));
        }
    return output;
}
} // namespace glc
