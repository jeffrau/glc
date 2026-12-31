#include "glc/json_api.hpp"
#include <charconv>
#include "affine_observable.hpp"
#include "classical.hpp"
#include "glc/band_series.hpp"
#include "glc/frequency_moments.hpp"
#include "glc/pade.hpp"
#include "ground_moments_json.hpp"
#include "ising_reference.hpp"
#include "json_values.hpp"
#include "local_json.hpp"
#include "quad.hpp"
#include "renyi_json.hpp"
#ifndef GLC_QUAD
#include "nlce_json.hpp"
#include "abstract_json.hpp"
#endif
#include "pair_layout.hpp"
#include "pair_target.hpp"
#include "particle_grading.hpp"
#include "site_measurements.hpp"
#include "site_order.hpp"
#include "site_probe.hpp"
#include "static_json.hpp"
#include "symmetry_internal.hpp"
#include "symmetry_json.hpp"
#include "thermal_json.hpp"
#include "thermal_renyi.hpp"
#include "thermal_response.hpp"
#include "thermal_cumulants.hpp"
#include "virtual_hopping.hpp"
#ifdef GLC_WITH_EXACT
namespace glc::exact {
Json run(Json, int, Progress, const char *);
}
#endif
#include "finite_kernels.hpp"
#include "glc/pairs.hpp"
#include "glc/isolated_pair.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string_view>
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

// Keep the algorithm defaults independent of the compact source optimization.
static bool plain_spin_sites(const json &input) {
    return ordinary_spin_sectors(input) && !input.contains("observable");
}

static bool energy_sites(const json &input) {
    return plain_spin_sites(input) && !input.at("expansion").value("excitations", false);
}

// Decide before allocating a full physical observable. Use the same policy
// for execution, CLI order overrides and symmetry-only inspection. Static
// insertions have their own support proof and run in a separate pass.
static std::string spin_algorithm(const json &input, bool auxiliary, std::size_t order) {
    const auto &e = input.at("expansion");
    if (e.contains("algorithm"))
        return e.at("algorithm").get<std::string>();
    if (auxiliary || energy_sites(input))
        return "sites";
    if (e.at("kind") != "ising" || e.value("two_particle", false) || e.contains("isolated_pair") ||
        input.contains("dynamics"))
        return "clusters";
    bool ordinary = true;
    if (e.contains("excitation_levels")) {
        const auto &levels = e.at("excitation_levels");
        const auto &atoms = input.at("model").at("sites");
        ordinary = levels == "all"
                       ? std::all_of(atoms.begin(), atoms.end(),
                                     [](const auto &a) { return a.value("twice_spin", 1) == 1; })
                       : levels.is_array() &&
                             std::all_of(levels.begin(), levels.end(),
                                         [](const auto &v) { return v == json::array({1}); });
    }
    return prefer_ising_sites(order, false, ordinary) ? "sites" : "clusters";
}

// A forced algorithm covers both passes. When omitted, let the static
// solver decide from the actual rotated operators, even for a mixed job.
static Limits static_limits(const json &e, Limits limits) {
    if (e.at("kind") == "ising" && !e.contains("algorithm")) {
        limits.site_clusters = false;
        limits.automatic_ising_sites = true;
    } else
        limits.automatic_ising_sites = false;
    return limits;
}

static bool measured_sites(const json &input, const std::string &algorithm) {
    const auto &e = input.at("expansion");
    return algorithm == "sites" && e.at("kind") == "ising" && input.contains("observable") &&
           ordinary_spin_sectors(input) && !e.value("excitations", false) &&
           !input.contains("ground_frequency_moments") && !input.contains("renyi_entropy");
}

static bool compact_spin_input(const json &input, const std::string &algorithm) {
    if (!plain_spin_sites(input) || input.contains("ground_frequency_moments") ||
        input.contains("renyi_entropy"))
        return false;
    const auto &e = input.at("expansion");
    const bool energy = !e.value("excitations", false);
    return input.value("limits", json::object()).value("site_level_bound", energy) &&
           (algorithm == "sites" || algorithm == "abstract_graphs");
}

static void check_spin_keys(const json &object, const std::string &where,
                            std::initializer_list<std::string_view> allowed) {
    if (!object.is_object())
        throw std::invalid_argument(where + " must be an object");
    for (const auto &[key, value] : object.items())
        if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("unknown " + where + " key: " + key);
}

static Model parse_model(const json &j, bool compact = false) {
    if(is_local_model(j)) throw std::invalid_argument("unsupported operation for a local-system model");
    check_spin_keys(j, "model", {"name", "dimension", "mu_b", "field", "lattice", "sites", "bonds"});
    if (!j.at("sites").is_array())
        throw std::invalid_argument("model.sites must be an array");
    if (j.contains("bonds") && !j.at("bonds").is_array())
        throw std::invalid_argument("model.bonds must be an array");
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
        check_spin_keys(s, "model.sites[" + std::to_string(m.atoms.size()) + "]",
                        {"twice_spin", "position", "g", "onsite", "field"});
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
        check_spin_keys(s, "model.bonds[" + std::to_string(m.bonds.size()) + "]",
                        {"a", "b", "delta", "J"});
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

static void check_probe_fields(const json &q, const std::string &kind, bool thermal) {
    const auto where = kind + (thermal ? " thermal observable" : " observable");
    if (kind == "bond")
        check_spin_keys(q, where, {"name", "kind", "bond_indices", "tensor", "tensors", "matrices"});
    else if (kind == "onsite")
        check_spin_keys(q, where, {"name", "kind", "matrices"});
}

static std::vector<int> bond_probe_ids(const json &q, const Model &m) {
    const auto ids = q.at("bond_indices").get<std::vector<int>>();
    const bool matrices = q.contains("matrices");
    if (matrices || q.contains("tensors")) {
        const auto &data = q.at(matrices ? "matrices" : "tensors");
        if (q.contains("tensor") || (matrices && q.contains("tensors")) || !data.is_array() ||
            data.size() != ids.size() || ids.empty() ||
            std::set<int>(ids.begin(), ids.end()).size() != ids.size())
            throw std::invalid_argument(matrices ? "expected one matrix per distinct oriented bond"
                                                 : "expected one tensor per distinct oriented bond");
    }
    for (int id : ids)
        if (id < 0 || std::size_t(id) >= m.bonds.size())
            throw std::invalid_argument("invalid bond index");
    return ids;
}

static Observable parse_probe(const json &q, const Model &m, bool thermal = false) {
    std::string kind = q.value("kind", std::string("spin"));
    if (kind == "spin" || kind == "moment") {
        auto spin = parse_spin_probe(q, m.atoms.size());
        return spin_observable(m, spin.direction, spin.weights, kind == "moment");
    }
    check_probe_fields(q, kind, thermal);
    if (thermal && kind == "bond") {
        const auto &ids = q.at("bond_indices");
        std::set<int> seen;
        if (!ids.is_array() || ids.empty())
            throw std::invalid_argument("thermal bond probe needs bond_indices");
        for (const auto &id : ids)
            if (!id.is_number_integer() || id < 0 || id >= m.bonds.size() ||
                !seen.insert(id.get<int>()).second)
                throw std::invalid_argument("invalid or duplicate thermal bond index");
    }
    if (kind == "bond") {
        const auto ids = bond_probe_ids(q, m);
        if (!q.contains("tensors") && !q.contains("matrices"))
            return bond_observable(m, ids, tensor(q.at("tensor")));
        auto out = spin_observable(m, Vec3::Zero());
        out.name = "bond_operator";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            int k = ids[i];
            if (q.contains("matrices"))
                out.bonds[k] = matrix(q.at("matrices")[i], int(out.bonds[k].rows()));
            else {
                auto value = bond_observable(m, {k}, tensor(q.at("tensors")[i]));
                out.bonds[k] = std::move(value.bonds[k]);
            }
        }
        return out;
    }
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
static Observable parse_observable(const json &j, const Model &m) {
    return j.contains("observable") ? parse_probe(j.at("observable"), m) : Observable{};
}

static void read_site_limits(Limits &limits, const json &l) {
    if (l.contains("max_local_workspace_bytes")) {
        const auto &v = l.at("max_local_workspace_bytes");
        if (!v.is_number_integer() || v <= 0)
            throw std::invalid_argument("max_local_workspace_bytes must be a positive integer");
        limits.max_dense_workspace_bytes = v.get<std::size_t>();
    }
    limits.site_graphs = l.value("site_graphs", true);
    limits.compact_states = l.value("compact_states", true);
    limits.reference_certificate = l.value("reference_certificate", true);
    limits.require_site_certificate = l.value("require_site_certificate", false);
    limits.site_level_bound = l.value("site_level_bound", false);
    limits.automatic_site_levels = !l.contains("site_level_bound");
}

// Shared by execution and symmetry inspection. Validate before deciding
// whether the full Observable (including every zero bond) is needed.
static std::optional<SiteProbe> plan_site_probe(const json &input, const Model &m,
                                                const Reference &ref, std::size_t order,
                                                const Limits &limits) {
    if (!use_site_probe(m, ref, order, limits))
        return {};
    const auto &q = input.at("observable");
    const auto kind = q.value("kind", std::string("spin"));
    check_probe_fields(q, kind, false);
    SiteProbe probe(m);
    bool ok = true;
    auto inspect = [&](const json &data, bool link, int index, std::size_t d) {
        if (d > std::size_t(std::numeric_limits<int>::max()) ||
            d > limits.max_dense_workspace_bytes / sizeof(Complex) / d)
            throw std::length_error("observable matrix exceeds max_local_workspace_bytes");
        const auto op = matrix(data, int(d));
        if (!op.allFinite())
            throw std::invalid_argument("observable must be finite and Hermitian");
        ok &= probe.matrix(m, ref, order, link, index, op);
    };
    if (kind == "spin" || kind == "moment") {
        const auto spin = parse_spin_probe(q, m.atoms.size());
        ok = probe.spin(m, ref, order, spin.direction, spin.weights, kind == "moment");
    } else if (kind == "bond") {
        const auto ids = bond_probe_ids(q, m);
        if (q.contains("matrices")) {
            for (std::size_t i = 0; i < ids.size(); ++i) {
                auto &b = m.bonds[ids[i]];
                const std::size_t da = m.atoms[b.a].twice_spin + 1, db = m.atoms[b.b].twice_spin + 1;
                if (da > std::size_t(std::numeric_limits<int>::max()) / db)
                    throw std::length_error("observable matrix exceeds index range");
                inspect(q.at("matrices")[i], true, ids[i], da * db);
            }
        } else if (q.contains("tensors")) {
            for (std::size_t i = 0; i < ids.size(); ++i)
                ok &= probe.bond(m, ref, order, ids[i], tensor(q.at("tensors")[i]));
        } else {
            const auto t = tensor(q.at("tensor"));
            for (int id : ids)
                ok &= probe.bond(m, ref, order, id, t);
        }
    } else if (kind == "onsite") {
        const auto &ops = q.at("matrices");
        if (ops.size() != m.atoms.size())
            throw std::invalid_argument("onsite observable needs one matrix per sublattice");
        for (std::size_t i = 0; i < ops.size(); ++i)
            inspect(ops.at(i), false, i, m.atoms[i].twice_spin + 1);
    } else
        throw std::invalid_argument("unknown observable kind");
    if (!ok) {
        if (limits.site_level_bound)
            throw std::invalid_argument("site_level_bound needs a certified diagonal observable");
        return {};
    }
    check_site_preparation(m, order, true, limits.max_dense_workspace_bytes);
    return probe;
}

static Observable full_site_probe(const json &input, const Model &m, const Limits &limits) {
    check_site_preparation(m, 0, false, limits.max_dense_workspace_bytes);
    return parse_observable(input, m);
}
static Observable thermal_observable(const json &q, const Model &m) {
    auto op = parse_probe(q, m, true);
    op.name = q.at("name").get<std::string>();
    return op;
}
static std::vector<Observable> thermal_observables(const json &input, const Model &m) {
    std::vector<Observable> batch;
    for (const auto &q : input.at("observables"))
        batch.push_back(thermal_observable(q, m));
    return batch;
}
#ifndef GLC_QUAD
constexpr std::size_t finite_matrix_limit = 1024;
struct FiniteComponents {
    std::size_t states = 1, sites = 1;
};

// A shifted bond alone can describe a collection of isolated dimers.
// Try assigning one image to each basis site in a component. A second
// image of the same site gives a walk by a nonzero lattice translation
// that can be repeated indefinitely. Ignore zero coupling placeholders.
// Return component maxima, or nothing if any component is extended.
static std::optional<FiniteComponents> finite_components(const Model &m) {
    std::vector<std::vector<const Bond *>> edges(m.atoms.size());
    for (auto &b : m.bonds)
        if (!b.exchange.isZero(0)) {
            edges[b.a].push_back(&b);
            edges[b.b].push_back(&b);
        }
    using Image = std::array<std::int64_t, 3>;
    std::vector<std::optional<Image>> images(m.atoms.size());
    std::vector<int> queue;
    FiniteComponents largest;
    for (int start = 0; start < int(images.size()); ++start) {
        if (images[start])
            continue;
        images[start] = Image{};
        queue.assign(1, start);
        std::size_t states = 1;
        for (std::size_t i = 0; i < queue.size(); ++i) {
            int u = queue[i];
            // Keep looking for winding even after the matrix cutoff.
            const auto dim = std::size_t(m.atoms[u].twice_spin) + 1;
            states = states > finite_matrix_limit / dim ? finite_matrix_limit + 1 : states * dim;
            for (auto *b : edges[u]) {
                bool forward = u == b->a;
                int v = forward ? b->b : b->a;
                auto image = *images[u];
                for (int j = 0; j < 3; ++j) {
                    std::int64_t shift = b->displacement[j];
                    image[j] += forward ? shift : -shift;
                }
                if (!images[v]) {
                    images[v] = image;
                    queue.push_back(v);
                } else if (*images[v] != image)
                    return std::nullopt;
            }
        }
        largest.states = std::max(largest.states, states);
        largest.sites = std::max(largest.sites, queue.size());
    }
    return largest;
}

// Only consider changing the enumeration when the caller left it open.
// A positive count cap has different units in the two enumerations. Also
// keep requests for particular symmetry actions or solver controls intact.
static bool automatic_graph_options(const json &input, const Limits &limits) {
    if (input.at("expansion").contains("algorithm") || limits.use_symmetry ||
        limits.max_clusters || limits.max_support_workspace_bytes < (64u << 20))
        return false;
    if (input.contains("symmetry"))
        for (const auto &[key, value] : input.at("symmetry").items())
            if (key != "enabled")
                return false;
    if (input.contains("limits"))
        for (const auto &[key, value] : input.at("limits").items())
            if (key != "threads" && key != "max_states" && key != "max_clusters" &&
                key != "max_local_workspace_bytes" && key != "max_support_workspace_bytes" &&
                key != "kernel_cache_bytes")
                return false;
    return true;
}

// Count identical directed exchanges at a branching vertex. This estimates
// reuse only. The actual catalogue matches the complete decorated graph.
// In particular, sharing a colour never identifies two physical bonds.
static bool prefer_graph_network(const Model &m, std::size_t order, bool hopping) {
    if (order < 4 || finite_components(m))
        return false;
    using tensor_key = std::array<Real, 9>;
    // Model validation already enforces one bond per physical pair.
    std::vector<std::size_t> degree(m.atoms.size());
    std::vector<std::set<tensor_key>> colours(m.atoms.size());
    for (const auto &b : m.bonds) {
        for (int x : b.displacement)
            if (x < -INT_MAX / 64 || x > INT_MAX / 64)
                return false;
        if (b.exchange.isZero(0))
            return false;
        tensor_key forward, reverse;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                forward[3 * i + j] = reverse[3 * j + i] = b.exchange(i, j);
        ++degree[b.a];
        ++degree[b.b];
        colours[b.a].insert(forward);
        colours[b.b].insert(reverse);
    }
    bool branching = false;
    for (std::size_t i = 0; i < degree.size(); ++i)
        if (degree[i] >= 3) {
            if (colours[i].size() < degree[i])
                return true;
            branching = true;
        }
    // On paths there is little geometric reuse. Compact hopping can still
    // save matrix assembly and wave work once a full path has >=512 states.
    if (!hopping || branching)
        return false;
    int dim = std::numeric_limits<int>::max();
    for (const auto &a : m.atoms)
        dim = std::min(dim, a.twice_spin + 1);
    std::size_t states = 1;
    for (std::size_t i = 0; i <= order && states < 512; ++i)
        states *= dim;
    return states >= 512;
}

static bool prefer_high_field_graphs(const json &input, const Model &m, const Limits &limits,
                                     std::size_t order, const ExcitationSpace &space) {
    const auto &e = input.at("expansion");
    if (order >= max_induced_sites || !automatic_graph_options(input, limits) ||
        limits.max_states || !limits.compact_states || !limits.site_graphs ||
        !limits.induced_optimizations || !limits.reference_certificate ||
        input.contains("dynamics") || input.contains("static_structure") ||
        input.contains("static_response") || e.contains("auxiliary_field") ||
        std::any_of(space.levels.begin(), space.levels.end(),
                    [](const auto &v) { return v.size() != 1 || v.front() != 1; }))
        return false;
    if (input.contains("observable")) {
        const auto kind = input.at("observable").value("kind", "spin");
        if (kind != "spin" && kind != "moment")
            return false;
    }
    return prefer_graph_network(m, order, true);
}

// The cluster basis stops growing with the order on a finite system, while
// the orderings in local products do not. Matrices win by orders of magnitude
// on dimers and small rings. Isolated spins are cheap either way. Leave larger
// systems to local products, and low orders whose dense buffers may not fit
// one worker. At high order a clear refusal beats a run that never ends.
static bool small_finite_system(const json &input, const Model &m, const Limits &limits,
                                std::size_t order, std::size_t field_order) {
    const auto finite = finite_components(m);
    if (!finite || finite->sites == 1 || finite->states > finite_matrix_limit ||
        (limits.max_states && finite->states > *limits.max_states))
        return false;
    if (order > 9)
        return true;
    std::size_t sources = input.contains("observable");
    if (input.contains("observables"))
        sources += input.at("observables").size();
    // Bound all requested contractions before sector splitting. A spatial
    // susceptibility may place each source on every site of a component.
    auto buffers = thermal_detail::trace_buffers(sources, sources, field_order);
    if (input.contains("spatial_susceptibilities")) {
        const auto placed = sources * finite->sites;
        buffers = std::max(buffers, thermal_detail::trace_buffers(placed, placed, 2));
    }
    return buffers <= limits.dense_bytes_per_worker() / sizeof(Complex) /
                          finite->states / finite->states;
}

// Positive moments require sector traces in the integer kernel. The
// crossover depends on the total number of Hamiltonian insertions.
// Isotropic exchange lets all spin components share an integer trace.
// See benchmarks/performance/thermal_dispatch.md.
static bool prefer_product_moments(const Model &m, std::size_t total, std::size_t probes) {
    const int spin = m.atoms.front().twice_spin; // integer eligibility implies equal spins
    if (spin < 3 || (spin <= 4 && total < 4))
        return false;
    if (spin == 3 && total < 6) {
        bool isotropic = std::all_of(m.bonds.begin(), m.bonds.end(), [](const Bond &b) {
            return b.exchange(0, 0) == b.exchange(1, 1) &&
                   b.exchange(1, 1) == b.exchange(2, 2);
        });
        if (isotropic && (total < 5 || probes > 1))
            return false;
    }
    return !finite_components(m);
}

// Choose once before any graph work. Retain matrix graphs for bond
// measurements, where the local rank depends on the supplied operator.
static bool prefer_thermal_products(const json &input, const Model &m, const Limits &limits,
                                    std::size_t order, std::size_t field_order, bool integer) {
    constexpr auto cap = thermal_detail::Products::max_order;
    if (order > cap || input.contains(qfi_key) || input.contains("thermal_cumulants") ||
        std::none_of(m.atoms.begin(), m.atoms.end(), [](auto &a) { return a.twice_spin > 1; }))
        return false;
    if (!integer && small_finite_system(input, m, limits, order, field_order))
        return false;
    auto bond = [](const json &q) {
        return q.is_object() && q.value("kind", "spin") == "bond";
    };
    auto bonds = [&](const json &ops) { return std::any_of(ops.begin(), ops.end(), bond); };
    if ((input.contains("observable") && bond(input.at("observable"))) ||
        (input.contains("observables") && bonds(input.at("observables"))))
        return false;
    if (input.contains("static_structure") && input.at("static_structure").contains("probes") &&
        bonds(input.at("static_structure").at("probes")))
        return false;
    if (!input.contains("thermal_frequency_moments"))
        return !integer;
    auto powers = frequency_request(input, order, [](const json &) {});
    auto &probes = input.at("thermal_frequency_moments").at("probes");
    const auto highest = *powers.rbegin();
    if (bonds(probes) || order + highest > cap)
        return false;
    return !integer || (highest > 0 && prefer_product_moments(m, order + highest, probes.size()));
}

// Choosing the enumeration is distinct from choosing the trace kernel within
// abstract graphs. Only promote requests where the integer trace wins both.
static std::string thermal_kernel(const json &input, const Model &m, const Limits &limits,
                                  int order, std::size_t field_order, bool covariance_only) {
    const bool forced = input.at("expansion").value("algorithm", "") == "abstract_graphs";
    if (forced) {
        const auto kernel = input.value("limits", json::object()).value("thermal_graph_kernel", "auto");
        if (kernel != "auto")
            return kernel;
    } else if (covariance_only || order > abstract_ht::integer_order_limit(m.atoms.front().twice_spin) ||
               !automatic_graph_options(input, limits) || !prefer_graph_network(m, order, false))
        return "clusters";

    const bool integer = integer_thermal_request(input, m, order, forced ? nullptr : &limits);
    if (!forced && !integer)
        return "clusters";
    if (prefer_thermal_products(input, m, limits, order, field_order, integer))
        return forced ? "products" : "clusters";
    return integer ? "integer" : "general";
}
#endif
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
        (e.value("excitations", false) &&
         input.value("limits", json::object()).value("site_level_bound", false)))
        throw std::invalid_argument("auxiliary_field requires floating Ising sites with energy, "
                                    "an observable or ordinary one-particle excitations. "
                                    "site_level_bound excludes excitations with auxiliary_field");
    return fields;
}

static std::vector<Real> check_expansion_request(const json &input, bool coupled = false) {
    if (input.contains("frequency_moments") || input.at("expansion").at("kind") == "frequency_moments")
        throw std::invalid_argument("use frequency_moments as a standalone calculation");
    if (input.at("expansion").value("algorithm", "") == "abstract_graphs") {
        auto common = input;
        common["expansion"].erase("algorithm");
        // The graph parser handles exact arithmetic after shared shape checks.
        if (common["expansion"].value("arithmetic", "floating") == "rational")
            common["expansion"]["arithmetic"] = "floating";
        check_thermal_request(common);
    } else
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
    // An explicitly continued Ising branch can be metastable. Only scalar
    // series can opt in, never a gap, response or excited-state calculation.
    if (e.contains("reference_branch") &&
        (e.at("reference_branch") != "formal" || e.at("kind") != "ising" ||
         e.value("arithmetic", "floating") != "floating" || is_local_model(model) || coupled ||
         e.value("excitations", false) || e.value("two_particle", false) ||
         e.contains("isolated_pair") || input.contains("static_response") ||
         input.contains("static_structure") || input.contains("ground_frequency_moments") ||
         input.contains("renyi_entropy") || input.contains("dynamics")))
        throw std::invalid_argument(
            "reference_branch='formal' requires floating Ising energy or expectation values");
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
    if (algorithm == "virtual") {
        if (e.at("kind") != "high_field" || !e.value("excitations", false) ||
            is_local_model(model) || e.value("arithmetic", "floating") != "floating")
            throw std::invalid_argument("virtual requires ordinary high_field spin excitations");
        check_spin_keys(input, "virtual request", {"model", "expansion", "limits", "symmetry",
                                                  "conventions"});
        check_spin_keys(e, "virtual expansion", {"kind", "order", "arithmetic", "algorithm",
                                                 "reference_fields", "excitations", "momenta",
                                                 "evaluate_at"});
        if (input.contains("limits"))
            check_spin_keys(input.at("limits"), "virtual limits",
                            {"threads", "max_states", "max_support_workspace_bytes",
                             "max_local_workspace_bytes", "parity_bloch", "projective_bloch"});
        if (input.value("symmetry", json::object()).value("enabled", false))
            throw std::invalid_argument("virtual hopping uses translations only");
        const auto &options = input.value("limits", json::object());
        if (options.contains("threads") && (!options.at("threads").is_number_integer() ||
            options.at("threads") < 1 || options.at("threads") > 256))
            throw std::invalid_argument("virtual threads must be an integer in [1,256]");
    }
    if (e.contains("reference_fields") &&
        (e.at("kind") != "high_field" || e.contains("reference_axes") ||
         (algorithm != "clusters" && algorithm != "sites" && algorithm != "virtual" &&
          algorithm != "abstract_graphs") ||
         is_local_model(input.at("model")) || e.value("arithmetic", "floating") != "floating"))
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
    if (e.at("kind") != "local_product" && e.value("arithmetic", "floating") == "floating" &&
        !is_local_model(model)) {
        check_spin_keys(e, "expansion",
                        {"kind", "order", "arithmetic", "field_order", "algorithm", "excitations",
                         "excitation_levels", "momenta", "evaluate_at", "reference_axes",
                         "reference_fields", "auxiliary_field", "two_particle", "particle_grading",
                         "isolated_pair", "reference_branch"});
        check_spin_keys(input, "request",
                        {"model", "expansion", "limits", "symmetry", "observable", "observables",
                         "susceptibilities", "spatial_susceptibilities", "dynamics",
                         "static_response", "static_structure", "thermal_frequency_moments",
                         "quantum_fisher_information", "thermal_cumulants", "experimental",
                         "ground_frequency_moments", "renyi_entropy", "conventions"});
        if (input.contains("limits"))
            check_spin_keys(input.at("limits"), "limits",
                            {"threads", "worker_batch_size", "max_clusters", "max_states",
                             "max_local_dimension", "max_local_workspace_bytes",
                             "max_support_workspace_bytes", "max_pair_workspace_bytes",
                             "kernel_cache_bytes", "thermal_graph_kernel",
                             "selection_rules", "parallel_enumeration",
                             "sector_blocks", "compact_states", "reuse_response",
                             "reference_certificate", "reference_observable_identity",
                             "high_field_graphs", "high_field_orbits", "excitation_graphs",
                             "pair_probe_pruning", "pair_reduction",
                             "parity_bloch", "projective_bloch",
                             "ising_boundary_reuse", "rectangle_real_arithmetic",
                             "rectangle_order_cone", "site_graphs", "site_orbits", "site_level_bound",
                             "site_charge_pruning", "site_independent_set_pruning", "induced_optimizations",
                             "require_site_certificate", "thermal_graphs", "thermal_orbits",
                             "thermal_defer_sources", "thermal_profile", "thermal_parallel_prepare",
                             "thermal_connected_subsets", "thermal_scalar_sources",
                             "thermal_real_arithmetic", "thermal_half_powers", "thermal_spin_flip",
                             "thermal_sparse_weights", "thermal_leaf_components", "thermal_path_weights",
                             "thermal_bridge_responses", "thermal_pendant_cycle_weights",
                             "thermal_bicyclic_weights", "thermal_next_cycle_weights",
                             "thermal_next_path_weights", "thermal_exact_zeros",
                             "thermal_order_bound_zeros", "thermal_known_prefixes",
                             "thermal_compensated_sums"});
        // Fixed-axis and disabled symmetry can bypass the extended parser.
        if (input.contains("symmetry"))
            check_symmetry_keys(input.at("symmetry"));
    }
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
    if (!e.contains("reference_branch"))
        check_ising_reference(m, ref);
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
    if (const auto &r = p.reduction; r.enabled)
        encoded["reduction"] = {
            {"screened_graphs", r.screened_graphs},       {"zero_graphs", r.zero_graphs},
            {"excluded_position_pairs", r.excluded_rows}, {"representatives", r.representatives},
            {"expanded_rows", r.expanded_rows},           {"wave_solves", r.wave_solves},
            {"skipped_columns", r.skipped_columns},       {"linear", r.linear}};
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
            bool preserve = token.find_first_of("eE.") != std::string_view::npos;
            if (!preserve && token.size() > 18) {
                // Resource limits can use the entire unsigned JSON range.
                // Keep integers numeric if they round-trip without conversion
                // to floating point, even when they have 19 or 20 digits.
                const auto *end = token.data() + token.size();
                auto fits = [&](auto value) {
                    const auto [ptr, ec] = std::from_chars(token.data(), end, value);
                    return ec == std::errc{} && ptr == end;
                };
                preserve = !(token.front() == '-' ? fits(std::int64_t{}) : fits(std::uint64_t{}));
            }
            if (preserve) {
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
    const auto arithmetic = input.at("expansion").value("arithmetic", "floating");
    if (arithmetic == "floating" || arithmetic == "double") {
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
    if (input.contains("thermal_cumulants")) {
        const auto &expansion = input.at("expansion");
        if (coupled || expansion.at("kind") != "high_temperature" ||
            is_local_model(input.at("model")) ||
            expansion.value("arithmetic", "floating") != "floating" ||
            (expansion.value("algorithm", "clusters") != "clusters" &&
             expansion.value("algorithm", "clusters") != "abstract_graphs") ||
            expansion.value("excitations", false) || expansion.contains("excitation_levels"))
            throw std::invalid_argument("cumulants require ordinary floating thermal spins");
    }
    const auto auxiliary = check_expansion_request(input, coupled);
    const auto &request = input.at("expansion");
    if (request.at("kind") == "local_product" || is_local_model(input.at("model")))
        return run_local_json(input, override_order, std::move(progress), GLC_VERSION, false,
                              covariance_only, coupled);
    const bool rational_graphs = request.value("algorithm", "clusters") == "abstract_graphs" &&
                                 request.at("kind") == "high_temperature" &&
                                 request.value("arithmetic", "floating") == "rational";
    if (has_static_request(input) && !rational_graphs &&
        (request.value("arithmetic", "floating") != "floating" ||
         (request.value("algorithm", "clusters") != "clusters" &&
          request.value("algorithm", "clusters") != "sites" &&
          request.value("algorithm", "clusters") != "abstract_graphs")))
        throw std::invalid_argument("static_response and static_structure require floating "
                                    "zero-temperature interaction or site clusters");
    const bool direct = request.contains("isolated_pair");
    const bool pairs = direct || request.value("two_particle", false);
    auto mode = request.value("arithmetic", "floating");
    if (pairs) {
        if (mode != "floating")
            throw std::invalid_argument("two_particle requires floating arithmetic");
        if ((request.at("kind") != "high_field" && request.at("kind") != "ising") ||
            (request.value("algorithm", "clusters") != "clusters" &&
             request.value("algorithm", "clusters") != "abstract_graphs"))
            throw std::invalid_argument("two_particle requires high_field or ising and "
                                        "algorithm=clusters or abstract_graphs");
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
    int requested = override_order >= 0 ? override_order : request.value("order", 4);
    if (requested < 0)
        throw std::invalid_argument("order must be nonnegative");
    std::size_t order = requested;
    auto algorithm = spin_algorithm(input, !auxiliary.empty(), order);
    const bool measured = measured_sites(input, algorithm);
    if (level_bound && ((input.contains("observable") && !measured) || input.contains("dynamics")))
        throw std::invalid_argument("site_level_bound supports only single diagonal Ising site insertions");
    Model m = parse_model(input.at("model"), measured || compact_spin_input(input, algorithm));
    const auto &expansion = input.at("expansion");
    std::string kind = expansion.at("kind");
    Limits limits;
    const auto &l = input.value("limits", json::object());
    read_site_limits(limits, l);
    Observable q;
    if (!measured && input.contains("observable"))
        q = kind == "ising" ? full_site_probe(input, m, limits) : parse_observable(input, m);
    std::vector<Observable> probes;
    if (input.contains("dynamics")) {
        if (kind == "high_temperature")
            throw std::invalid_argument(
                "one-particle dynamical weights require a zero-temperature expansion");
        for (const auto &entry : input.at("dynamics").at("probes")) {
            auto probe = parse_probe(entry, m);
            probe.name = entry.value("name", std::string("probe_") + std::to_string(probes.size()));
            probes.push_back(std::move(probe));
        }
        if (probes.empty())
            throw std::invalid_argument("dynamics.probes must contain at least one probe");
    }
    if (l.contains("max_states")) {
        const auto &v = l.at("max_states");
        // This cap is on product addresses for compact spin sites. Actual
        // rows and nonzeros still have their own storage-index checks.
        const bool wide = (kind == "ising" || kind == "high_field") &&
                          (algorithm == "sites" || algorithm == "abstract_graphs") &&
                          limits.site_graphs && limits.compact_states && limits.reference_certificate &&
                          probes.empty() && !expansion.value("two_particle", false);
        constexpr auto address_limit = std::min<std::uint64_t>(
            std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::size_t>::max());
        const auto cap = wide ? address_limit : std::numeric_limits<int>::max();
        // Test signed values before conversion. Very large unsigned JSON
        // integers must never be compared after narrowing to a signed type.
        if (!v.is_number_integer() || (!v.is_number_unsigned() && v.get<std::int64_t>() <= 0) ||
            v.get<std::uint64_t>() == 0 || v.get<std::uint64_t>() > cap)
            throw std::invalid_argument("max_states must be a positive integer in the state index range");
        limits.max_states = v.get<std::size_t>();
    }
    if (l.contains("max_support_workspace_bytes")) {
        const auto &v = l.at("max_support_workspace_bytes");
        if (!v.is_number_integer() || v <= 0)
            throw std::invalid_argument("max_support_workspace_bytes must be a positive integer");
        limits.max_support_workspace_bytes = v.get<std::size_t>();
    }
    limits.max_clusters = cluster_limit_from_json(l);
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
    if (l.contains("thermal_graph_kernel") &&
        (kind != "high_temperature" || expansion.value("algorithm", "") != "abstract_graphs"))
        throw std::invalid_argument("thermal_graph_kernel requires thermal abstract_graphs");
    if (l.contains("pair_reduction") && (expansion.value("algorithm", "") != "abstract_graphs" ||
                                         !expansion.value("two_particle", false)))
        throw std::invalid_argument("pair_reduction requires abstract_graphs and two_particle");
    limits.pair_reduction = l.value("pair_reduction", true);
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
    limits.ising_boundary_reuse = l.value("ising_boundary_reuse", true);
    limits.rectangle_real_arithmetic = l.value("rectangle_real_arithmetic", true);
    limits.rectangle_order_cone = l.value("rectangle_order_cone", true);
    limits.automatic_ising_sites = false;
    limits.automatic_reference_field_sites = false;
    limits.reference_observable_identity = l.value("reference_observable_identity", true);
    limits.site_orbits = l.value("site_orbits", true);
    limits.induced_optimizations = l.value("induced_optimizations", true);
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
#ifndef GLC_QUAD
        const auto kernel = thermal_kernel(input, m, limits, requested, field_order, covariance_only);
        const bool graphs = kernel != "clusters";
        limits.thermal_products = kernel == "products";
        limits.abstract_graphs = limits.thermal_products || kernel == "general";
        if (limits.thermal_products && input.contains(qfi_key))
            throw std::invalid_argument("thermal_graph_kernel=products does not support QFI");
        if (limits.abstract_graphs && input.contains("thermal_cumulants"))
            throw std::invalid_argument("general thermal graphs do not support thermal_cumulants");
        auto graph_output = [&] {
            if (input.contains("observables"))
                for (const auto &probe : input.at("observables"))
                    if (probe.value("kind", "spin") == "bond")
                        thermal_observable(probe, m).validate(m);
            abstract_json(out, input, m, requested, limits, std::move(progress));
        };
        if (graphs && !limits.abstract_graphs && !input.contains("thermal_cumulants")) {
            graph_output();
            return out;
        }
#endif
        if (input.contains("thermal_cumulants") && !covariance_only) {
            if (field_order != 2 && !input.contains("observables") && !input.contains("observable"))
                throw std::invalid_argument("field_order requires a thermal observable");
            if (limits.require_site_certificate || limits.site_level_bound)
                throw std::invalid_argument(
                    "require_site_certificate and site_level_bound need Ising sites");
            const auto &section = input.at("thermal_cumulants");
            check_spin_keys(section, "thermal_cumulants", {"probes", "orders"});
            if (!section.contains("probes") || !section.at("probes").is_array() ||
                section.at("probes").empty() || !section.contains("orders") ||
                !section.at("orders").is_array() || section.at("orders").empty())
                throw std::invalid_argument("cumulants need nonempty probes and orders");
            std::vector<int> orders;
            std::vector<Observable> operators;
            std::vector<std::string> names;
            for (const auto &k : section.at("orders")) {
                if (!k.is_number_integer() || k < 1 || k > 32 ||
                    std::find(orders.begin(), orders.end(), k.get<int>()) != orders.end())
                    throw std::invalid_argument(
                        "expected distinct cumulant orders from 1 through 32");
                orders.push_back(k.get<int>());
            }
            check_cumulant_storage(m, section.at("probes").size(), limits);
            for (const auto &spec : section.at("probes")) {
                if (!spec.is_object() || !spec.contains("name") || !spec.at("name").is_string() ||
                    spec.at("name").get<std::string>().empty() ||
                    spec.value("kind", "spin") == "bond")
                    throw std::invalid_argument("cumulants need named onsite probes");
                auto op = thermal_observable(spec, m);
                op.validate(m);
                if (std::find(names.begin(), names.end(), op.name) != names.end())
                    throw std::invalid_argument("duplicate cumulant probe name");
                names.push_back(op.name);
                operators.push_back(std::move(op));
            }
#ifndef GLC_QUAD
            if (expansion.value("algorithm", "") == "abstract_graphs") {
                graph_output();
                return out;
            }
#endif
            auto c = thermal_cumulants(m, order, operators, orders, limits, progress);
            out["thermal_cumulants"] = {
                {"names", names},
                {"orders", orders},
                {"convention", "derivatives at t=0 of log Tr[exp(t M) exp(-beta H)]"},
                {"site_clusters", c.clusters},
                {"graph_count", c.graphs},
                {"finite_traces", c.traces},
                {"largest_trace_states", c.states},
                {"trace_workspace_per_worker", c.bytes},
                {"tree_classes", c.trees},
                {"branch_classes", c.branches},
                {"placements_by_size", c.placements},
                {"graphs_by_size", c.unique},
                {"forbidden_weight_residual", c.cancelled},
                {"enumeration_seconds", c.enumeration_seconds},
                {"solve_seconds", c.solve_seconds}};
            for (std::size_t i = 0; i < names.size(); ++i)
                for (std::size_t j = 0; j < orders.size(); ++j)
                    add("cumulant_" + std::to_string(i) + "_" + std::to_string(orders[j]),
                        c.series[i][j], "beta");
            if (!input.contains("observables") && !input.contains("observable") &&
                !input.contains("static_structure") &&
                !input.contains("thermal_frequency_moments") && !input.contains(qfi_key) &&
                !input.contains("susceptibilities") &&
                !input.contains("spatial_susceptibilities")) {
                out["backend"] = kind;
                out["worker_threads"] = limits.threads;
                out["cluster_count"] = c.clusters;
                out["cluster_kind"] = "induced site translation classes";
                out["phase_seconds"] = {{"enumeration", c.enumeration_seconds},
                                        {"solve", c.solve_seconds}};
                add("log_partition", c.log_partition, "beta");
                auto energy = Real(-1) * c.log_partition.derivative();
                add("energy", energy, "beta");
                add("heat_capacity_over_kB", c.log_partition.derivative().derivative().shifted(2),
                    "beta");
                add("entropy_over_kB", c.log_partition + energy.shifted(1), "beta");
                return out;
            }
        }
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
        add("log_partition", r.log_partition, "beta");
        add("energy", r.energy, "beta");
        add("heat_capacity_over_kB", r.heat_capacity, "beta");
        add("entropy_over_kB", r.entropy, "beta");
        if (q.enabled) {
            add("observable", r.expectation, "beta");
            add("susceptibility", r.susceptibility, "beta");
            out["source_convention"] = "H(source)=H-source*Q; susceptibility=d<Q>/d(source)";
        }
        if (limits.abstract_graphs) {
            out["algorithm"] = "abstract_graphs";
            out["kernel"] = limits.thermal_products ? "local_product_graph" : "matrix_site_graph";
            out["cluster_kind"] = "induced thermal site graphs";
            out["cluster_count"] = r.clusters;
            out["worker_threads"] = r.worker_threads;
            out["finite_traces"] = r.finite_traces;
            out["phase_seconds"] = r.phase_seconds;
            out["forbidden_weight_residual"] = double(r.forbidden_weight_residual);
            out["abstract_graphs"] = {{"topologies", r.clusters},
                                      {"embeddings", r.cluster_orbits},
                                      {"subtractions", r.enumeration.candidates},
                                      {"largest_product_dimension", r.largest_cluster_states},
                                      {"largest_workspace_bytes", r.peak_dense_workspace}};
            if (limits.thermal_products) {
                auto &stats = out["abstract_graphs"];
                stats["connected_multisets"] = r.product_multisets;
                stats["trace_orderings"] = r.product_orderings;
            }
            return out;
        }
        out["algorithm"] = "clusters";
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
    } else if (kind == "high_field" || kind == "ising") {
        const auto ref = parse_reference(expansion, m, auxiliary);
        std::optional<SiteProbe> diagonal;
        if (measured) {
            diagonal = plan_site_probe(input, m, ref, order, limits);
            // The original physical inputs decide eligibility. A later full
            // matrix (possibly cleaned or rounded) must never be recertified.
            limits.automatic_site_levels = false;
            if (!diagonal)
                q = full_site_probe(input, m, limits);
        }
        if (expansion.contains("reference_branch"))
            out["reference_branch"] = "formal";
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
            limits.abstract_graphs = expansion.value("algorithm", "") == "abstract_graphs";
            limits.site_clusters |= limits.abstract_graphs;
            out["algorithm"] = limits.abstract_graphs ? "abstract_graphs"
                               : limits.site_clusters ? "sites"
                                                      : "clusters";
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
#ifndef GLC_QUAD
        if (kind == "high_field" && excitations && !pairs &&
            prefer_high_field_graphs(input, m, limits, order, excitation_space))
            algorithm = "abstract_graphs";
#endif
        if (algorithm != "clusters" && algorithm != "rectangles" && algorithm != "sites" &&
            algorithm != "virtual" && algorithm != "abstract_graphs")
            throw std::invalid_argument("unknown zero-temperature algorithm");
        if (algorithm == "rectangles" && symmetry_detail::enabled(limits))
            throw std::invalid_argument("combined symmetry unavailable for rectangles");
        if (algorithm == "rectangles" && excitations)
            throw std::invalid_argument(
                "finite rectangles currently compute ground observables only");
        limits.abstract_graphs = algorithm == "abstract_graphs";
        limits.site_clusters = algorithm == "sites" || limits.abstract_graphs;
        run_static_json<Observable>(
            out, input, static_limits(expansion, limits), int(m.atoms.size()),
            [&](const json &part) {
                auto probe = parse_probe(part, m);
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
        } else if (algorithm == "virtual") {
            VirtualStats stats;
            r = virtual_hopping(m, ref, order, limits, progress, stats);
            out["virtual_hopping"] = {
                {"cumulative_states", stats.states},
                {"configurations", stats.states.back()},
                {"reference_gap_margin", stats.gap_margin},
                {"max_hermiticity_residual", stats.hermiticity_error},
                {"peak_support_bytes", stats.support_bytes},
                {"peak_wave_bytes", stats.wave_bytes},
                {"spin_preparation_bytes", stats.preparation_bytes},
                {"vacuum_certificate", "zero transverse torque and no pair creation"},
                {"representation", "translation classes with real-space displacements"}};
        } else if (algorithm == "rectangles") {
            r = ising_rectangles(m, q, ref, order, limits, progress);
        } else {
            if (diagonal) {
                try {
                    r = bounded_site_expectation(m, *diagonal, ref, order, limits, progress);
                } catch (const SiteCertificateFailure &) {
                    if (limits.require_site_certificate)
                        throw;
                    // Discard all partial sums and restore the complete physical source.
                    diagonal.reset();
                    q = full_site_probe(input, m, limits);
                }
            }
            if (!diagonal) {
                // Native and JSON callers use the same coloured-support test.
                // Leave independent passes, bounded insertions and every
                // explicit algorithm on their requested paths.
                if (algorithm == "sites" && !expansion.contains("algorithm") &&
                    kind == "ising" && ordinary_spin_sectors(input) && auxiliary.empty() &&
                    !measured && !input.contains("ground_frequency_moments") &&
                    !input.contains("renyi_entropy")) {
                    limits.automatic_ising_sites = true;
                    limits.site_clusters = false;
                }
                r = zero_temperature(m, q, ref, order, limits, excitations, progress, probes,
                                     excitation_space);
                if (r.used_sites) {
                    limits.site_clusters = true;
                    if (r.abstract_embeddings) {
                        limits.abstract_graphs = true;
                        algorithm = "abstract_graphs";
                    }
                }
            }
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
        out["cluster_limit_counts"] = limits.abstract_graphs ? "induced site graphs"
                                      : r.cluster_orbits     ? "orbit representatives"
                                                             : "translation classes";
        out["phase_seconds"] = r.phase_seconds;
        if (algorithm != "rectangles" && algorithm != "virtual")
            out["enumeration"] = encode_enumeration(r.enumeration);
        out["largest_cluster_states"] = r.largest_cluster_states;
        out["largest_wavefunction_entries"] = r.largest_wavefunction_entries;
        out["rectangle_order_cone"] = r.rectangle_order_cone;
        out["observable_from_reference_energy"] = r.observable_from_reference_energy;
        if (r.observable_from_reference_energy)
            out["reference_observable_factor"] = r.reference_observable_factor;
        out["reference_screening"] = {{"certified_clusters", r.certified_reference_clusters},
                                      {"full_diagonal_clusters", r.full_reference_screens}};
        if (r.corner_reference_clusters)
            out["ising_corner_clusters"] = r.corner_reference_clusters;
        out["forbidden_weight_residual"] = r.forbidden_weight_residual;
        out["worker_threads"] = r.worker_threads;
        out["kernel_batching"] = {{"cluster_limit", r.cluster_batch_limit},
                                  {"nonempty_batches", r.worker_batches},
                                  {"evaluated_kernels", r.batched_kernels},
                                  {"largest_kernel_batch", r.largest_worker_batch}};
        out["phase_timing"] = "worker phase durations are summed; total is wall time";
        if (limits.abstract_graphs) {
            out["abstract_graphs"] = {{"topologies", r.clusters},
                                      {"embeddings", r.abstract_embeddings},
                                      {"subtractions", r.abstract_subtractions}};
            out["enumeration_reduction"] = "induced site graphs";
        }
        if (r.used_sites)
            out["induced_kernels"] = {
                {"deletion_maps", r.deletion_maps}, {"composed_parents", r.composed_parents},
                {"compact_operators", r.compact_operators}, {"packed_sectors", r.packed_sectors},
                {"omitted_sectors", r.omitted_sectors},
                {"metric_orders_saved", r.metric_orders_saved},
                {"tiled_sectors", r.tiled_sectors}, {"gathered_sectors", r.gathered_sectors},
                {"indexed_operators", r.indexed_operators}, {"reused_components", r.reused_components},
                {"parallel_parents", r.parallel_parents},
                {"parallel_placements", r.parallel_placements}};
        out["cluster_kind"] = limits.abstract_graphs      ? "induced site graphs"
                              : algorithm == "virtual"    ? "no cluster enumeration"
                              : algorithm == "rectangles" ? "finite rectangles"
                              : algorithm == "sites"      ? "induced site translation classes"
                                                          : "interaction translation classes";
        out["excitation_method"] =
            algorithm == "virtual" ? "normalized Bloch on exact-vacuum virtual configurations"
            : direct ? "direct isolated pair shell with energy-ordered projective normalization"
            : pairs ? "joint projective transformation of vacuum, singles and unordered pairs"
            : r.rooted_excitations ? "rooted projective transformation, selected local levels"
            : r.hopping_method == HoppingMethod::unitary ? "unitary"
            : r.hopping_method == HoppingMethod::parity_bloch ? "parity Bloch"
            : r.hopping_method == HoppingMethod::projective
                ? "parity Bloch or projective cluster-additive transformation"
                : "not requested";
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
            r.high_field_graphs      ? "exact colored high-field graph for ground kernels"
            : limits.abstract_graphs ? "canonical marked site graph"
            : algorithm == "sites" && limits.site_graphs && (probes.empty() || r.response_clusters)
                ? "exact colored operator graph, reduced weight"
                : "exact finite-matrix data";
        if (pairs)
            out["symmetry"]["scope"] = "ground/static calculation only, pairs use translations";
        out["compact_states"] = !pairs && !r.rooted_excitations && limits.compact_states &&
                                (probes.empty() || r.response_clusters);
        if (!pairs && r.used_sites && (q.enabled || diagonal) && probes.empty())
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
        if (q.enabled || diagonal)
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
            dynamics["algorithm"] =
                limits.abstract_graphs ? "marked response with canonical graph subtraction"
                : r.response_clusters  ? "probe-rooted interaction clusters"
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
    if (input.contains("expansion") && input.at("expansion").is_object() &&
        input.at("expansion").value("algorithm", "") == "abstract_graphs" &&
        input.at("expansion").at("kind") != "high_temperature") {
        const auto &e = input.at("expansion");
        auto kind = e.at("kind");
        if ((kind != "high_field" && kind != "ising" && kind != "local_product") ||
            e.value("arithmetic", "floating") != "floating" || e.contains("auxiliary_field") ||
            e.contains("isolated_pair") || input.contains("renyi_entropy") ||
            input.at("model").contains("classical_schema") ||
            (input.value("symmetry", json::object()).value("enabled", false) &&
             (kind != "ising" || !ordinary_spin_sectors(input) ||
              (!e.value("excitations", false) && input.contains("observable")) ||
              input.contains("ground_frequency_moments"))))
            throw std::invalid_argument("abstract_graphs needs floating product or Ising "
                                        "expansions without isolated pairs, "
                                        "auxiliary field or entropy. Spatial symmetry requires ordinary Ising energy or hopping");
    } else if (input.contains("expansion") && input.at("expansion").is_object() &&
               input.at("expansion").value("algorithm", "") == "abstract_graphs") {
        const auto &e = input.at("expansion");
        const auto mode = e.value("arithmetic", "floating");
        if (e.at("kind") != "high_temperature" || input.at("model").contains("classical_schema") ||
            is_local_model(input.at("model")) || (mode != "floating" && mode != "rational"))
            throw std::invalid_argument("abstract_graphs requires floating or rational thermal spins");
        check_spin_keys(input, "abstract_graphs request",
                        {"model", "expansion", "limits", "symmetry", "observable", "observables",
                         "susceptibilities", "spatial_susceptibilities", "static_structure",
                         "thermal_cumulants", "thermal_frequency_moments",
                         "quantum_fisher_information"});
        check_spin_keys(e, "abstract_graphs expansion",
                        {"kind", "order", "arithmetic", "algorithm", "field_order"});
        if (input.contains("symmetry"))
            check_spin_keys(input.at("symmetry"), "abstract_graphs symmetry", {"enabled"});
        if (input.contains("limits")) {
            const auto &l = input.at("limits");
            if (mode == "floating")
                check_spin_keys(l, "abstract_graphs limits",
                                {"threads", "max_states", "max_clusters", "kernel_cache_bytes",
                                 "max_local_workspace_bytes", "max_support_workspace_bytes",
                                 "thermal_graph_kernel"});
            else
                check_spin_keys(l, "abstract_graphs limits",
                                {"threads", "max_states", "max_clusters", "kernel_cache_bytes",
                                 "max_support_workspace_bytes", "exact_workspace_bytes",
                                 "exact_retained_bytes"});
            for (auto &[key, v] : l.items()) {
                if (key == "max_clusters") {
                    cluster_limit_from_json(l);
                    continue;
                }
                if (key == "thermal_graph_kernel") {
                    if (v != "auto" && v != "general" && v != "integer" && v != "products")
                        throw std::invalid_argument("thermal_graph_kernel must be auto, integer, general or products");
                    continue;
                }
                if (!v.is_number_integer() || v < (key == "kernel_cache_bytes" ? 0 : 1) ||
                    (key == "threads" && v > 256))
                    throw std::invalid_argument("invalid abstract_graphs limit " + key);
            }
        }
    }
    if (input.contains("thermal_cumulants") &&
        (input.at("expansion").at("kind") != "high_temperature" ||
         input.at("model").contains("classical_schema") ||
         input.contains("renyi_mutual_information") || input.contains("experimental")))
        throw std::invalid_argument("cumulants require ordinary quantum high-temperature spins");
    if (input.at("expansion").at("kind") == "strong_coupling") {
#ifndef GLC_QUAD
        return strong_coupling_json(input, override_order, std::move(progress), GLC_VERSION);
#else
        throw std::invalid_argument("strong_coupling requires floating arithmetic");
#endif
    }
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
    if (input.contains("renyi_mutual_information") ||
        (input.contains("experimental") && input.at("experimental") == "thermal_renyi_v1")) {
        const auto &m = input.at("model");
        if (m.contains("classical_schema") || is_local_model(m))
            throw std::invalid_argument("thermal Renyi requires ordinary quantum spin sites");
        const bool rational = input.at("expansion").value("arithmetic", "floating") == "rational";
        return experimental::thermal_renyi_json(input, override_order, std::move(progress),
                                                 rational ? Model{} : parse_model(m));
    }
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
    if (input.at("expansion").value("algorithm", "") == "abstract_graphs")
        return run_json(input);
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
    const auto &expansion = input.at("expansion");
    const int n = expansion.value("order", 4);
    if (n < 0)
        throw std::invalid_argument("order must be nonnegative");
    const auto algorithm = spin_algorithm(input, !auxiliary.empty(), n);
    const bool sites = algorithm == "sites" || algorithm == "abstract_graphs";
    const bool measured = measured_sites(input, algorithm);
    Model m = parse_model(input.at("model"), measured || compact_spin_input(input, algorithm));
    std::string kind = expansion.at("kind");
    const auto options = input.value("limits", json::object());
    const auto ref = parse_reference(expansion, m, auxiliary);
    std::optional<SiteProbe> diagonal;
    Observable q;
    Limits l;
    read_site_limits(l, options);
    if (l.site_level_bound && input.contains("observable") && !measured)
        throw std::invalid_argument("site_level_bound requires a single diagonal Ising site observable");
    if (measured) {
        diagonal = plan_site_probe(input, m, ref, n, l);
        if (!diagonal)
            q = full_site_probe(input, m, l);
    } else if (kind == "ising" && input.contains("observable"))
        q = full_site_probe(input, m, l);
    else
        q = parse_observable(input, m);
    const bool bounded = diagonal || options.value("site_level_bound", false) ||
        (sites && energy_sites(input) && !options.contains("site_level_bound") &&
         options.value("site_graphs", true) && options.value("compact_states", true) &&
         options.value("reference_certificate", true) && n >= 0 &&
         std::any_of(m.atoms.begin(), m.atoms.end(), [n](const Atom &a) {
             return site_level_cap(a.twice_spin, n, false) < a.twice_spin;
         }) && bounded_vacuum_supported(m, ref));
    if (bounded && (!sites || (kind != "ising" && !energy_sites(input)) ||
                    (input.contains("observable") && !diagonal) || input.contains("dynamics")))
        throw std::invalid_argument("site_level_bound needs supported Ising or reference_fields sites");
    Model indexing;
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
            if (diagonal)
                diagonal->apply(p);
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
                probes.push_back(prepare(parse_probe(entry, m)));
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
        read_site_limits(l, limits);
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
            scratch, input, static_limits(expansion, l), int(m.atoms.size()),
            [&](const json &part) {
                auto op = parse_probe(part, m);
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
            auto probe = parse_probe(entry, m);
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
