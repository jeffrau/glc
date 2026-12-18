#include "symmetry_internal.hpp"
#include "cluster_geometry.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#ifdef GLC_HAVE_SPGLIB
#include <spglib.h>
#endif
namespace glc {
static bool same(const Matrix &a, const Matrix &b, Real tolerance) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a - b).norm() <= tolerance * std::max(a.norm(), b.norm());
}
static Matrix reverse_pair(const Matrix &m, int da, int db) {
    Matrix out(m.rows(), m.cols());
    for (int a = 0; a < da; ++a)
        for (int b = 0; b < db; ++b)
            for (int c = 0; c < da; ++c)
                for (int d = 0; d < db; ++d)
                    out(b + db * a, d + db * c) = m(a + da * b, c + da * d);
    return out;
}
static PermutationSymmetry identity(const Prepared &p) {
    PermutationSymmetry operation;
    for (int i = 0; i < 3; ++i)
        operation.rotation[i][i] = operation.inverse[i][i] = 1;
    for (std::size_t i = 0; i < p.model->atoms.size(); ++i) {
        operation.basis_map.push_back(i);
        operation.basis_shift.push_back({});
    }
    for (std::size_t i = 0; i < p.terms.size(); ++i) {
        operation.term_map.push_back(i);
        operation.term_shift.push_back({});
    }
    return operation;
}
bool spglib_available() {
#ifdef GLC_HAVE_SPGLIB
    return true;
#else
    return false;
#endif
}
std::vector<SymmetryGenerator> symmetry_detail::discover(const Model &model,
                                                         Real geometry_tolerance) {
#ifndef GLC_HAVE_SPGLIB
    throw std::runtime_error(
        "this build has no spglib support; configure with an installed spglib package");
#else
    Tensor lattice = model.lattice.transpose();
    if (std::abs(lattice.determinant()) <= 1e-14L * std::pow(lattice.norm(), 3))
        throw std::invalid_argument(
            "symmetry inference requires three independent embedding lattice vectors");
    double cell[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            cell[i][j] = double(lattice(i, j));
    std::vector<std::array<double, 3>> positions;
    std::vector<int> types;
    for (const auto &atom : model.atoms) {
        positions.push_back(
            {double(atom.position[0]), double(atom.position[1]), double(atom.position[2])});
        types.push_back(atom.twice_spin);
    }
    auto data = std::unique_ptr<SpglibDataset, decltype(&spg_free_dataset)>(
        spg_get_dataset(cell, reinterpret_cast<const double (*)[3]>(positions.data()), types.data(),
                        types.size(), double(geometry_tolerance)),
        &spg_free_dataset);
    if (!data)
        throw std::runtime_error(std::string("spglib geometry search failed: ") +
                                 spg_get_error_message(spg_get_error_code()));
    std::vector<SymmetryGenerator> out(data->n_operations);
    for (int n = 0; n < data->n_operations; ++n)
        for (int i = 0; i < 3; ++i) {
            out[n].translation[i] = data->translations[n][i];
            for (int j = 0; j < 3; ++j)
                out[n].rotation[i][j] = data->rotations[n][i][j];
        }
    return out;
#endif
}
SymmetryInfo infer_permutation_symmetries(const Prepared &p, Real geometry_tolerance,
                                          Real tensor_tolerance) {
    if (!std::isfinite(geometry_tolerance) || !std::isfinite(tensor_tolerance) ||
        geometry_tolerance <= 0 || tensor_tolerance < 0)
        throw std::invalid_argument("invalid symmetry tolerances");
    SymmetryInfo info;
    info.available = spglib_available();
    info.operations.push_back(identity(p));
    const auto &model = *p.model;
    const Tensor lattice = model.lattice.transpose();
    auto candidates = symmetry_detail::discover(model, geometry_tolerance);
    info.candidates = candidates.size();
    std::set<std::vector<int>> seen;
    auto action_key = [&](const PermutationSymmetry &op) {
        std::vector<int> key;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < model.dimension; ++j)
                key.push_back(op.rotation[i][j]);
        for (std::size_t a = 0; a < model.atoms.size(); ++a) {
            key.push_back(op.basis_map[a]);
            for (int x : op.basis_shift[a])
                key.push_back(x);
        }
        return key;
    };
    seen.insert(action_key(info.operations[0]));
    for (const auto &candidate : candidates) {
        PermutationSymmetry op;
        Tensor rotation;
        bool valid = true;
        std::string reason;
        for (int i = 0; i < 3; ++i) {
            op.translation[i] = candidate.translation[i];
            for (int j = 0; j < 3; ++j) {
                op.rotation[i][j] = candidate.rotation[i][j];
                rotation(i, j) = op.rotation[i][j];
                if (i >= model.dimension && j < model.dimension && op.rotation[i][j] != 0)
                    valid = false;
            }
        }
        if (!valid) {
            ++info.rejected["translation_subspace"];
            continue;
        }
        Tensor inverse = rotation.inverse();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                op.inverse[i][j] = std::llround(inverse(i, j));
        std::set<int> mapped;
        for (std::size_t a = 0; a < model.atoms.size() && valid; ++a) {
            Vec3 target = rotation * model.atoms[a].position + op.translation;
            int found = -1;
            Cell shift{};
            for (std::size_t b = 0; b < model.atoms.size(); ++b)
                if (model.atoms[a].twice_spin == model.atoms[b].twice_spin &&
                    (p.physical_twice_spin.empty() ||
                     p.physical_twice_spin[a] == p.physical_twice_spin[b])) {
                    Vec3 delta = target - model.atoms[b].position, integer;
                    for (int k = 0; k < 3; ++k)
                        integer[k] = std::round(delta[k]);
                    bool active = true;
                    for (int k = model.dimension; k < 3; ++k)
                        if (integer[k] != 0)
                            active = false;
                    if (active && (lattice * (delta - integer)).norm() <= geometry_tolerance) {
                        if (found >= 0) {
                            valid = false;
                            break;
                        }
                        found = b;
                        for (int k = 0; k < 3; ++k)
                            shift[k] = int(integer[k]);
                    }
                }
            if (found < 0 || !mapped.insert(found).second) {
                valid = false;
                break;
            }
            op.basis_map.push_back(found);
            op.basis_shift.push_back(shift);
        }
        if (!valid) {
            ++info.rejected["site_mapping"];
            continue;
        }
        // These operations permute sites while holding spin coordinates fixed.
        // No spatial axial-vector or pseudospin representation is assumed.
        for (std::size_t a = 0; a < model.atoms.size(); ++a) {
            int b = op.basis_map[a];
            if ((model.atoms[a].g - model.atoms[b].g).norm() >
                tensor_tolerance * std::max(model.atoms[a].g.norm(), model.atoms[b].g.norm())) {
                valid = false;
                reason = "g_tensor";
                break;
            }
            if (!same(p.onsite[a], p.onsite[b], tensor_tolerance)) {
                valid = false;
                reason = "onsite_or_field";
                break;
            }
            for (int k = 0; k < 3; ++k)
                if (!same(p.spins[a][k], p.spins[b][k], tensor_tolerance)) {
                    valid = false;
                    reason = "reference_basis";
                    break;
                }
            if (!valid)
                break;
            if (!same(p.q_onsite[a], p.q_onsite[b], tensor_tolerance)) {
                valid = false;
                reason = "observable";
                break;
            }
        }
        if (!valid) {
            ++info.rejected[reason];
            continue;
        }
        std::vector<int> bond_map(model.bonds.size(), -1);
        std::vector<bool> reversed(model.bonds.size(), false);
        for (std::size_t i = 0; i < model.bonds.size(); ++i) {
            const auto &bond = model.bonds[i];
            int a = op.basis_map[bond.a], b = op.basis_map[bond.b];
            Cell delta = symmetry_detail::rotate(op.rotation, bond.displacement) +
                         op.basis_shift[bond.b] - op.basis_shift[bond.a];
            for (std::size_t j = 0; j < model.bonds.size(); ++j) {
                const auto &candidate = model.bonds[j];
                if (candidate.a == a && candidate.b == b && candidate.displacement == delta) {
                    bond_map[i] = j;
                    break;
                }
                if (candidate.a == b && candidate.b == a &&
                    candidate.displacement == Cell{} - delta) {
                    bond_map[i] = j;
                    reversed[i] = true;
                    break;
                }
            }
            if (bond_map[i] < 0) {
                valid = false;
                reason = "bond_graph";
                break;
            }
            const auto &target = model.bonds[bond_map[i]];
            Tensor expected = reversed[i] ? Tensor(bond.exchange.transpose()) : bond.exchange;
            if ((target.exchange - expected).norm() >
                tensor_tolerance * std::max(target.exchange.norm(), expected.norm())) {
                valid = false;
                reason = "exchange_tensor";
                break;
            }
            Matrix observable = reversed[i]
                                    ? reverse_pair(p.q_bonds[i], model.atoms[bond.a].twice_spin + 1,
                                                   model.atoms[bond.b].twice_spin + 1)
                                    : p.q_bonds[i];
            if (!same(observable, p.q_bonds[bond_map[i]], tensor_tolerance)) {
                valid = false;
                reason = "observable";
                break;
            }
            if (p.diagonal_links[i] != p.diagonal_links[bond_map[i]]) {
                valid = false;
                reason = "reference_connectivity";
                break;
            }
        }
        if (!valid) {
            ++info.rejected[reason];
            continue;
        }
        for (const auto &term : p.terms) {
            int target = -1;
            Cell origin = op.basis_shift[term.sites[0].basis];
            bool reverse = false;
            for (std::size_t j = 0; j < p.terms.size(); ++j) {
                const auto &candidate = p.terms[j];
                if (term.model_bond < 0 && candidate.model_bond < 0 &&
                    candidate.sites[0].basis == op.basis_map[term.sites[0].basis]) {
                    target = j;
                    break;
                }
                if (term.model_bond >= 0 && candidate.model_bond == bond_map[term.model_bond]) {
                    target = j;
                    reverse = reversed[term.model_bond];
                    break;
                }
            }
            if (target < 0) {
                valid = false;
                reason = "perturbation_terms";
                break;
            }
            if (reverse)
                origin = symmetry_detail::rotate(op.rotation, term.sites[1].cell) +
                         op.basis_shift[term.sites[1].basis];
            Matrix h = reverse
                           ? reverse_pair(term.h, model.atoms[term.sites[0].basis].twice_spin + 1,
                                          model.atoms[term.sites[1].basis].twice_spin + 1)
                           : term.h;
            Matrix q = reverse
                           ? reverse_pair(term.q, model.atoms[term.sites[0].basis].twice_spin + 1,
                                          model.atoms[term.sites[1].basis].twice_spin + 1)
                           : term.q;
            if (!same(h, p.terms[target].h, tensor_tolerance) ||
                !same(q, p.terms[target].q, tensor_tolerance)) {
                valid = false;
                reason = "perturbation_or_source";
                break;
            }
            op.term_map.push_back(target);
            op.term_shift.push_back(origin);
        }
        if (!valid) {
            ++info.rejected[reason];
            continue;
        }
        if (seen.insert(action_key(op)).second)
            info.operations.push_back(std::move(op));
    }
    return info;
}
void restrict_to_local_probes(SymmetryInfo &info, const std::vector<Prepared> &probes,
                              Real tolerance) {
    std::erase_if(info.operations, [&](const PermutationSymmetry &operation) {
        auto reject = [&]() {
            ++info.rejected["dynamical_probe"];
            return true;
        };
        for (const auto &probe : probes) {
            for (std::size_t a = 0; a < probe.q_onsite.size(); ++a)
                if (!same(probe.q_onsite[a], probe.q_onsite[operation.basis_map[a]], tolerance))
                    return reject();
            const auto &model = *probe.model;
            for (std::size_t i = 0; i < model.bonds.size(); ++i) {
                const auto &bond = model.bonds[i];
                int a = operation.basis_map[bond.a], b = operation.basis_map[bond.b];
                Cell delta = symmetry_detail::rotate(operation.rotation, bond.displacement) +
                             operation.basis_shift[bond.b] - operation.basis_shift[bond.a];
                bool matched = false;
                for (std::size_t j = 0; j < model.bonds.size(); ++j) {
                    const auto &candidate = model.bonds[j];
                    bool forward =
                        candidate.a == a && candidate.b == b && candidate.displacement == delta;
                    bool reverse = candidate.a == b && candidate.b == a &&
                                   candidate.displacement == Cell{} - delta;
                    if (!forward && !reverse)
                        continue;
                    Matrix expected =
                        forward ? probe.q_bonds[i]
                                : reverse_pair(probe.q_bonds[i], model.atoms[bond.a].twice_spin + 1,
                                               model.atoms[bond.b].twice_spin + 1);
                    if (!same(expected, probe.q_bonds[j], tolerance))
                        return reject();
                    matched = true;
                    break;
                }
                if (!matched)
                    return reject();
            }
        }
        return false;
    });
}
std::size_t symmetry_detail::closed_term_group_size(const SymmetryInfo &group, int dim) {
    auto key = [&](const PermutationSymmetry &x, const PermutationSymmetry &y) {
        std::vector<int> k;
        for (int i = 0; i < dim; ++i) {
            Cell e{};
            e[i] = 1;
            auto d = symmetry_detail::rotate(x.rotation, symmetry_detail::rotate(y.rotation, e));
            k.insert(k.end(), d.begin(), d.end());
        }
        Cell shift{};
        for (int i = 0; i < int(y.term_map.size()); ++i) {
            auto j = y.term_map[i];
            k.push_back(x.term_map[j]);
            auto s = symmetry_detail::rotate(x.rotation, y.term_shift[i]) + x.term_shift[j];
            if (!i)
                shift = s;
            for (int v : s - shift)
                k.push_back(v);
        }
        return k;
    };
    std::set<std::vector<int>> keys;
    for (auto &x : group.operations)
        keys.insert(key(x, group.operations.front()));
    for (auto &x : group.operations)
        for (auto &y : group.operations)
            if (!keys.contains(key(x, y)))
                return 0;
    return keys.size();
}

Cluster transform_cluster(const PermutationSymmetry &op, const Cluster &cluster) {
    Cluster mapped;
    mapped.reserve(cluster.size());
    for (auto instance : cluster)
        mapped.push_back(
            {op.term_map[instance.term],
             symmetry_detail::rotate(op.rotation, instance.origin) + op.term_shift[instance.term]});
    return mapped;
}
template <class Geometry>
static SymmetryCanonical orbit_minimum(const Geometry &p, const Cluster &cluster,
                                       const SymmetryInfo &info) {
    SymmetryCanonical best{cluster, 0, {}};
    for (std::size_t i = 1; i < info.operations.size(); ++i) {
        const auto &op = info.operations[i];
        auto canonical = canonicalize(p, transform_cluster(op, cluster));
        if (canonical.terms < best.cluster)
            best = {std::move(canonical.terms), i, canonical.shift};
    }
    return best;
}
SymmetryCanonical canonicalize_symmetry(const Prepared &p, const Cluster &cluster,
                                        const SymmetryInfo &info) {
    return orbit_minimum(p, cluster, info);
}
Cluster support_representative(const SupportGeometry &p, Cluster c, const SymmetryInfo *orbits) {
    auto translated = canonicalize(p, std::move(c));
    if (!orbits)
        return std::move(translated.terms);
    return orbit_minimum(p, translated.terms, *orbits).cluster;
}
Site transform_site(const PermutationSymmetry &op, Site site) {
    return {symmetry_detail::rotate(op.rotation, site.cell) + op.basis_shift.at(site.basis),
            op.basis_map.at(site.basis)};
}
Site inverse_transform_site(const PermutationSymmetry &op, Site site, Cell canonical_shift) {
    auto it = std::find(op.basis_map.begin(), op.basis_map.end(), site.basis);
    if (it == op.basis_map.end())
        throw std::logic_error("invalid symmetry basis map");
    int original = it - op.basis_map.begin();
    return {
        symmetry_detail::rotate(op.inverse, site.cell + canonical_shift - op.basis_shift[original]),
        original};
}
} // namespace glc
