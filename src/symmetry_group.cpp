#include "symmetry_internal.hpp"
#include <chrono>
#include <numeric>
namespace glc::symmetry_detail {
namespace {
using Key = std::vector<int>;
Key key(const PermutationSymmetry &op, int dim) {
    Key k;
    for (auto &r : op.rotation)
        k.insert(k.end(), r.begin(), r.begin() + dim);
    for (std::size_t a = 0; a < op.basis_map.size(); ++a) {
        k.push_back(op.basis_map[a]);
        for (int x : op.basis_shift[a] - op.basis_shift.front())
            k.push_back(x);
    }
    return k;
}
IntegerRotation integer(const Tensor &m) {
    IntegerRotation r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            require(std::abs(m(i, j)) <= 4096, "lattice_rotation");
            r[i][j] = int(std::llround(m(i, j)));
        }
    return r;
}
Candidate compose(const Candidate &g, const Candidate &h) {
    Candidate q;
    auto &a = q.op;
    a.rotation = integer(tensor(g.op.rotation) * tensor(h.op.rotation));
    a.inverse = integer(tensor(h.op.inverse) * tensor(g.op.inverse));
    a.translation = tensor(g.op.rotation) * h.op.translation + g.op.translation;
    q.action.anti = g.action.anti != h.action.anti;
    for (int i = 0; i < int(h.op.basis_map.size()); ++i) {
        int j = h.op.basis_map[i];
        a.basis_map.push_back(g.op.basis_map[j]);
        a.basis_shift.push_back(rotate(g.op.rotation, h.op.basis_shift[i]) + g.op.basis_shift[j]);
        q.action.frame.emplace_back(g.action.frame[j] *
                                    conjugate(h.action.frame[i], g.action.anti));
        if (!h.action.constituents.empty()) {
            auto &p = q.action.constituents.emplace_back();
            for (int k : h.action.constituents[i])
                p.push_back(g.action.constituents[j][k]);
        }
    }
    auto common = a.basis_shift.front();
    for (auto &shift : a.basis_shift)
        shift = shift - common;
    a.translation -= vec(common);
    return q;
}
bool equivalent(const Candidate &a, const Candidate &b, Real tol) {
    if (a.action.anti != b.action.anti || a.action.constituents != b.action.constituents)
        return false;
    for (std::size_t i = 0; i < a.action.frame.size(); ++i) {
        auto &x = a.action.frame[i], &y = b.action.frame[i];
        Complex f = (y.conjugate().cwiseProduct(x)).sum() / Real(x.rows());
        if (std::abs(f) < Real(0.5) ||
            (x - y * (f / std::abs(f))).norm() > tol * std::sqrt(Real(x.rows())))
            return false;
    }
    return true;
}
// Projective lifts can differ even when the action on the active lattice is identical.
struct Group {
    std::vector<Candidate> elements;
    std::map<Key, std::vector<int>> index;
    const Limits &l;
    SymmetryInfo &info;
    int find(const Candidate &c) const {
        auto it = index.find(key(c.op, 3));
        if (it != index.end())
            for (int i : it->second)
                if (equivalent(elements[i], c, l.symmetry_tensor_tolerance))
                    return i;
        return -1;
    }
    void add(Candidate c) {
        if (find(c) >= 0)
            return;
        auto &r = *l.symmetry;
        if (elements.size() >= r.max_operations)
            throw std::length_error("symmetry group exceeds max_operations, check generator order");
        info.bytes += sizeof(Candidate);
        for (auto &m : c.action.frame)
            info.bytes += m.size() * sizeof(Complex);
        for (auto &m : c.action.sector)
            info.bytes += m.size() * sizeof(Complex);
        if (info.bytes > r.max_bytes)
            throw std::length_error("symmetry group exceeds max_bytes");
        index[key(c.op, 3)].push_back(int(elements.size()));
        elements.push_back(std::move(c));
    }
};
std::vector<SymmetryGenerator> spatial_candidates(const Model &m, const Limits &l) {
    auto sp = discover(m, l.symmetry_geometry_tolerance);
    // spglib returns translations modulo all three embedding vectors.
    // In inactive directions there is a unique allowed lift, obtained
    // from the mean position of the entire basis.
    Vec3 center = Vec3::Zero();
    for (auto &atom : m.atoms)
        center += atom.position;
    center /= Real(m.atoms.size());
    for (auto &g : sp) {
        Vec3 t = center - tensor(g.rotation) * center;
        for (int i = m.dimension; i < 3; ++i)
            g.translation[i] = t[i];
    }
    return sp;
}
} // namespace
std::vector<SymmetryGenerator> candidates(const Input &in, const Model &m, const Limits &l,
                                          SymmetryInfo &info) {
    auto &r = *l.symmetry;
    if (r.mode == Mode::Explicit) {
        if (r.generators.empty())
            throw std::invalid_argument("explicit symmetry needs generators");
        return r.generators;
    }
    auto sp = spatial_candidates(m, l);
    if (r.mode == Mode::SpinSpace)
        return spin_space_candidates(in, m, l, sp, info);
    if (r.mode == Mode::Fixed)
        return sp;
    std::vector<SymmetryGenerator> result;
    for (auto g : sp) {
        if (r.mode == Mode::Axial) {
            Tensor lattice = m.lattice.transpose();
            Tensor q = lattice * tensor(g.rotation) * lattice.inverse();
            g.spin = q.determinant() < 0 ? Tensor(-q) : q;
            result.push_back(g);
            if (r.antiunitary) {
                g.spin = -*g.spin;
                g.antiunitary = true;
                result.push_back(g);
            }
        } else {
            Cell p{0, 1, 2};
            do {
                for (int mask = 0; mask < 8; ++mask) {
                    Tensor s = Tensor::Zero();
                    for (int i = 0; i < 3; ++i)
                        s(p[i], i) = (mask >> i) & 1 ? -1 : 1;
                    g.spin = s;
                    g.antiunitary = s.determinant() < 0;
                    if (!g.antiunitary || r.antiunitary)
                        result.push_back(g);
                }
            } while (std::next_permutation(p.begin(), p.end()));
        }
    }
    return result;
}
SymmetryInfo verify(Input &in, const Limits &l, const std::string &name) {
    auto start = std::chrono::steady_clock::now();
    auto &r = *l.symmetry;
    if (!std::isfinite(l.symmetry_geometry_tolerance) || l.symmetry_geometry_tolerance <= 0 ||
        !std::isfinite(l.symmetry_tensor_tolerance) || l.symmetry_tensor_tolerance <= 0 ||
        l.symmetry_tensor_tolerance >= 1e-4L || l.symmetry_geometry_tolerance >= 0.1L)
        throw std::invalid_argument("invalid combined symmetry tolerances");
    if (!r.axial_frames.empty()) {
        if (!in.local || (r.mode != Mode::Axial && r.mode != Mode::SpinSpace) ||
            r.axial_frames.size() != in.local->model.sites.size())
            throw std::invalid_argument("expected spin frames for every spin block");
        for (std::size_t a = 0; a < r.axial_frames.size(); ++a) {
            const auto &axes = r.axial_frames[a];
            if (axes.size() != in.local->model.sites[a].spins.size())
                throw std::invalid_argument("expected one spin frame per physical spin");
            for (const auto &f : axes)
                if (!f.allFinite() ||
                    (f.transpose() * f - Tensor::Identity()).norm() > l.symmetry_tensor_tolerance ||
                    !(f.determinant() > 0))
                    throw std::invalid_argument(
                        "spin frames must be right-handed orthonormal matrices");
        }
    }
    auto m = geometry(in);
    if (!m.lattice.allFinite() ||
        std::abs(m.lattice.determinant()) <= 1e-14L * std::pow(m.lattice.norm(), 3))
        throw std::invalid_argument("singular symmetry embedding");
    long double bytes = 0;
    for (int a = 0; a < int(m.atoms.size()); ++a) {
        const long double d =
            in.local ? in.local->model.sites[a].dimension() : m.atoms[a].twice_spin + 1;
        bytes += d * d * sizeof(Complex);
    }
    if (bytes > r.max_bytes)
        throw std::length_error("local symmetry frames exceed max_bytes");
    auto check_matrix = [&](const Matrix &x) {
        if (std::size_t(x.size()) > r.max_bytes / sizeof(Complex))
            throw std::length_error("symmetry operator exceeds max_bytes");
    };
    for (auto &b : in.graph.bond_h)
        check_matrix(b);
    for (auto &s : in.sources)
        check_matrix(s.matrix);
    SymmetryInfo info;
    info.available = true;
    RotationCache cache;
    bool explicit_group = r.mode == Mode::Explicit;
    Group group{{}, {}, l, info};
    SymmetryGenerator id;
    id.rotation = integer(Tensor::Identity());
    auto reject = [&](const Rejection &e) {
        ++info.rejected[e.reason];
        info.details.try_emplace(e.reason, e.detail);
    };
    try {
        auto c = make_action(in, m, id, l, true);
        verify_supports(c, in, l);
        group.add(std::move(c));
        auto list = candidates(in, m, l, info);
        info.candidates = list.size();
        for (auto &g : list) {
            try {
                require(!g.antiunitary || r.antiunitary, "antiunitary_disabled");
                require(!g.spin || g.local.empty(), "conflicting_spin_actions");
                auto op = make_action(in, m, g, l, false, &cache);
                verify_supports(op, in, l);
                group.add(std::move(op));
            } catch (const Rejection &e) {
                if (explicit_group)
                    throw std::invalid_argument("symmetry generator " + g.name + ": " + e.reason +
                                                " " + e.detail);
                reject(e);
            }
        }
        // Right multiplication by each generator visits every word once.
        if (explicit_group) {
            int count = group.elements.size();
            for (std::size_t i = 1; i < group.elements.size(); ++i)
                for (int j = 1; j < count; ++j) {
                    auto x = compose(group.elements[i], group.elements[j]);
                    if (group.find(x) < 0) {
                        verify_supports(x, in, l);
                        group.add(std::move(x));
                    }
                }
        }
        info.hamiltonian_actions = group.elements.size();
        if (in.internal) {
            const auto identity = key(group.elements.front().op, m.dimension);
            for (std::size_t i = 1; i < group.elements.size(); ++i)
                if (key(group.elements[i].op, m.dimension) == identity)
                    in.internal(group.elements[i].action);
        }
        complete_sources(in, group.elements, l, info);
        std::set<int> valid;
        for (int i = 0; i < int(group.elements.size()); ++i) {
            try {
                verify_sources(group.elements[i], in, l);
                valid.insert(i);
            } catch (const Rejection &e) {
                if (!i)
                    throw;
                reject(e);
            }
        }
        // Grow a closed subgroup. A noisy candidate cannot be used if even
        // one of its products or inverses failed the direct operator checks.
        std::set<int> members{0};
        std::vector<int> generators;
        for (int i : valid)
            if (!members.contains(i)) {
                auto gen = generators;
                gen.push_back(i);
                std::set<int> reached{0};
                std::vector<int> queue{0};
                bool closed = true;
                for (std::size_t k = 0; closed && k < queue.size(); ++k)
                    for (int j : gen) {
                        int target =
                            group.find(compose(group.elements[queue[k]], group.elements[j]));
                        if (!valid.contains(target)) {
                            closed = false;
                            break;
                        }
                        if (reached.insert(target).second)
                            queue.push_back(target);
                    }
                if (closed) {
                    members = std::move(reached);
                    generators = std::move(gen);
                } else
                    ++info.rejected["closure"];
            }
        info.internal_actions = members.size();
        if (!in.sources.empty())
            for (int i : members) {
                auto &x = group.elements[i];
                for (int j : members) {
                    auto &y = group.elements[j];
                    if (x.op.inverse != y.op.rotation || x.action.anti != y.action.anti)
                        continue;
                    if (group.find(compose(x, y)) == 0) {
                        x.action.inverse_channels = y.action.channels;
                        break;
                    }
                }
                require(!x.action.inverse_channels.empty(), "source_inverse");
            }
        std::set<Key> seen, lattice_maps;
        for (int i : members) {
            auto &c = group.elements[i];
            auto k = key(c.op, m.dimension);
            lattice_maps.insert(k);
            // Retain marker permutations even on coincident vertex placements.
            for (int t : c.op.term_map)
                k.push_back(t);
            for (auto d : c.op.term_shift)
                for (int v : d - c.op.basis_shift.front())
                    k.push_back(v);
            if (!seen.insert(k).second)
                continue;
            c.op.action = std::make_shared<const SymmetryAction>(std::move(c.action));
            info.operations.push_back(std::move(c.op));
        }
        info.lattice_maps = lattice_maps.size();
    } catch (const Rejection &e) {
        throw std::invalid_argument("symmetry verification: " + e.reason + " " + e.detail);
    }
    if (r.require_reduction && info.operations.size() <= 1)
        throw std::invalid_argument("no nontrivial symmetry for " + name);
    info.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (r.report)
        r.report(name, info);
    return info;
}
void collate_orbits(const Prepared &p, const SymmetryInfo &s, std::vector<Cluster> &clusters,
                    std::size_t budget) {
    if (s.operations.size() < 2)
        return;
    // Keep different support sizes strictly ordered for linked subtraction.
    for (std::size_t i = 0; i < clusters.size();) {
        auto j = i + 1;
        while (j < clusters.size() && clusters[j].size() == clusters[i].size())
            ++j;
        // Clustering the whole size level is optional. Once this scratch
        // estimate exceeds the allowance use only within-batch reuse.
        if ((j - i) > budget / (4 * sizeof(Cluster) + sizeof(Instance) * clusters[i].size() + 64)) {
            i = j;
            continue;
        }
        std::map<Cluster, std::vector<Cluster>> images;
        for (auto k = i; k < j; ++k) {
            auto rep = canonicalize_symmetry(p, clusters[k], s);
            images[std::move(rep.cluster)].push_back(std::move(clusters[k]));
        }
        for (auto &[_, list] : images)
            for (auto &c : list)
                clusters[i++] = std::move(c);
    }
}
std::vector<BatchReuse> group(const Prepared &p, const SymmetryInfo &s,
                              const std::vector<Cluster> &c, std::size_t start, std::size_t count) {
    std::vector<BatchReuse> out(count);
    for (std::size_t j = 0; j < count; ++j)
        out[j].parent = j;
    if (s.operations.size() < 2)
        return out;
    std::map<Cluster, std::size_t> locations;
    for (std::size_t j = 0; j < count; ++j)
        locations.emplace(c[start + j], j);
    for (std::size_t j = 0; j < count; ++j)
        if (out[j].parent == j)
            for (std::size_t op = 1; op < s.operations.size(); ++op) {
                auto img = canonicalize(p, transform_cluster(s.operations[op], c[start + j]));
                auto it = locations.find(img.terms);
                if (it != locations.end() && it->second > j && out[it->second].parent == it->second)
                    out[it->second] = {j, op, img.shift};
            }
    return out;
}
} // namespace glc::symmetry_detail

namespace glc {
std::vector<PermutationSymmetry> spatial_operations(const Model &m, Real tolerance) {
    using namespace symmetry_detail;
    if (m.dimension < 1 || m.dimension > 3 || m.atoms.empty() || !m.lattice.allFinite() ||
        !(tolerance > 0 && tolerance < 0.1L))
        throw std::invalid_argument("invalid spatial discovery input");
    for (const auto &a : m.atoms)
        if (!a.position.allFinite())
            throw std::invalid_argument("nonfinite basis position");
    Prepared geometry_only;
    geometry_only.model = &m;
    Input in(geometry_only);
    Limits limits;
    limits.symmetry_geometry_tolerance = tolerance;
    std::vector<PermutationSymmetry> result;
    for (const auto &g : spatial_candidates(m, limits)) {
        try {
            result.push_back(map_geometry(in, m, g, limits).op);
        } catch (const Rejection &e) {
            // Some operations of the embedding do not preserve a layer or rod.
            if (e.reason == "ambiguous_site")
                throw std::invalid_argument("ambiguous basis mapping, supply distinct labels");
            if (e.reason != "translation_subspace" && e.reason != "site_mapping")
                throw std::invalid_argument("invalid spatial operation: " + e.reason);
        }
    }
    if (result.empty())
        throw std::runtime_error("no spatial operations preserve this cell");
    return result;
}
} // namespace glc
