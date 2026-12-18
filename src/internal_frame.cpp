#include "internal_symmetry.hpp"
#include "local_symmetry.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <numbers>
#include <numeric>

namespace glc::local_detail {
namespace {
// A joint character is relative to the original physical basis here.
// Subtract the local vacuum charge only when forming product sums.
using Groups = std::map<Labels, Labels>;
using Actions = std::vector<VerifiedAction>;
void require(bool ok) {
    if (!ok)
        throw std::runtime_error("inconsistent internal symmetry frame");
}
Complex phase(int k, int order) {
    if (!k)
        return 1;
    if (2LL * k == order)
        return -1;
    if (4LL * k == order)
        return {0, 1};
    if (4LL * k == 3LL * order)
        return {0, -1};
    return std::polar(Real(1), 2 * std::numbers::pi_v<Real> * k / order);
}

// Enumerate the cosets of the current orbit under the next permutation.
// For l the first returning power, g^l takes the seed to old position r.
// A character must reproduce the phase there. This supports short orbits,
// dependent generators and simultaneous actions of different orders.
struct Character {
    Labels values;
    Labels exponents;
};
Matrix joint_basis(int site, int d, const Actions &actions, const Labels &mag, Groups &groups) {
    int common = 1;
    for (const auto &g : actions)
        if (g.permutes) {
            auto n = std::lcm<int64_t>(common, g.modulus);
            if (n > std::numeric_limits<int>::max())
                throw std::length_error("combined permutation order exceeds integer range");
            common = int(n);
        }
    Matrix u = Matrix::Zero(d, d);
    Labels index(d, -1);
    int col = 0;
    for (int seed = 0; seed < d; ++seed) {
        if (index[seed] >= 0)
            continue;
        Labels orbit{seed};
        index[seed] = 0;
        std::vector<Character> basis{{{}, {0}}};
        for (const auto &g : actions) {
            auto &p = g.local[site];
            if (!g.permutes) {
                for (auto &v : basis)
                    v.values.push_back(p[seed]);
                continue;
            }
            const int count = int(orbit.size());
            int length = 1;
            for (int t = p[seed]; index[t] < 0; t = p[t], ++length) {
                for (int j = 0; j < count; ++j) {
                    int x = p[orbit[(length - 1) * count + j]];
                    require(index[x] < 0);
                    index[x] = int(orbit.size());
                    orbit.push_back(x);
                }
            }
            int r = index[p[orbit[(length - 1) * count]]];
            require(r >= 0 && r < count && g.modulus % length == 0);
            std::vector<Character> next;
            for (const auto &v : basis) {
                const int step = common / g.modulus;
                int exp = (common - v.exponents[r]) % common;
                require(exp % step == 0 && exp / step % length == 0);
                for (int k = 0; k < length; ++k) {
                    int q = exp / step / length + k * (g.modulus / length);
                    auto &w = next.emplace_back();
                    w.values = v.values;
                    w.values.push_back(q);
                    for (int j = 0; j < length; ++j)
                        for (auto z : v.exponents)
                            w.exponents.push_back(
                                int((z - 1LL * j * q * step % common + common) % common));
                }
            }
            basis.swap(next);
        }
        require(orbit.size() == basis.size());
        Real norm = 1 / std::sqrt(Real(orbit.size()));
        for (auto &v : basis) {
            if (!mag.empty())
                v.values.push_back(mag[seed]);
            groups[v.values].push_back(col);
            for (int j = 0; j < int(orbit.size()); ++j)
                u(orbit[j], col) = norm * phase(v.exponents[j], common);
            ++col;
        }
    }
    require(col == d);
    return u;
}

Labels magnetization(const LocalSystem &s, const Actions &actions, int site) {
    if (s.spins.empty())
        return {};
    int d = s.dimension(), stride = 1;
    Labels m(d);
    for (const auto &a : s.spins) {
        int t = a.twice_spin;
        if (t < 1 || t > 100 || stride > d / (t + 1))
            return {};
        for (int i = 0; i < d; ++i)
            m[i] += t - 2 * (i / stride % (t + 1));
        stride *= t + 1;
    }
    if (stride != d)
        return {};
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < d; ++i)
            if (m[i] != m[j] && s.h0(i, j) != Complex{})
                return {};
    for (const auto &g : actions)
        if (g.permutes)
            for (int i = 0; i < d; ++i)
                if (m[i] != m[g.local[site][i]])
                    return {};
    return m;
}

struct Level {
    Real energy;
    int j, m;
    Labels q;
    Vector v;
};
using Levels = std::vector<Level>;

// For a physical permutation, total spin and the permutation characters
// commute. Resolve the multiplicities on highest weights and carry the
// SAME rotation to all other M. The rank is fixed by character counts
// at M=J and M=J+1, independent of numerical eigenvalue splittings.
Levels spin_levels(const LocalFrame &f, const Groups &groups, const Matrix &u,
                   const Actions &actions, const std::map<int, Labels> &diagonal) {
    using Weights = std::map<int, Labels>;
    std::map<Labels, Weights> by_charge;
    for (auto &[labels, indices] : groups) {
        Labels q = labels;
        q.pop_back();
        for (size_t i = 0; i < q.size(); ++i)
            if (!actions[i].permutes)
                q[i] = 0;
        by_charge[q][labels.back()] = indices;
    }
    std::map<int, Weights> copies;
    for (int j = 0; j < f.energies.size(); ++j)
        copies[f.coupled_spins[j].back()][f.twice_m[j]].push_back(j);
    Levels result;
    for (auto &[spin, ms] : copies) {
        const auto &top = ms.at(spin);
        Matrix t = f.rotation(Eigen::placeholders::all, top);
        for (auto &[perm, weights] : by_charge) {
            int rank = int(weights[spin].size()) - int(weights[spin + 2].size());
            require(rank >= 0 && rank <= int(top.size()));
            if (!rank)
                continue;
            Matrix projector = t.adjoint() * u(Eigen::placeholders::all, weights[spin]);
            Eigen::SelfAdjointEigenSolver<Matrix> sectors(projector * projector.adjoint());
            require(sectors.info() == Eigen::Success);
            for (int i = 0; i < int(top.size()); ++i)
                require(std::abs(sectors.eigenvalues()[i] - (i >= int(top.size()) - rank)) <
                        1e-11L);
            Matrix basis = sectors.eigenvectors().rightCols(rank);
            Matrix reduced = basis.adjoint() * f.energies(top).asDiagonal() * basis;
            Eigen::SelfAdjointEigenSolver<Matrix> eig(reduced);
            require(eig.info() == Eigen::Success);
            Matrix mix = basis * eig.eigenvectors();
            for (int m = spin; m >= -spin; m -= 2) {
                auto &cols = ms.at(m);
                require(cols.size() == top.size());
                auto q = perm;
                for (size_t i = 0; i < q.size(); ++i)
                    if (!actions[i].permutes)
                        q[i] = diagonal.at(m)[i];
                Matrix vectors = f.rotation(Eigen::placeholders::all, cols) * mix;
                for (int j = 0; j < rank; ++j)
                    result.push_back({eig.eigenvalues()[j], spin, m, q, vectors.col(j)});
            }
        }
    }
    return result;
}

bool already_diagonal(LocalFrame &f, int site, const Actions &actions,
                      std::vector<InternalSector> &sectors) {
    for (size_t k = 0; k < actions.size(); ++k) {
        const auto &g = actions[k];
        const auto &a = g.local[site];
        auto &q = sectors[k].charges[site];
        q.resize(a.size());
        for (int j = 0; j < f.rotation.cols(); ++j) {
            int seed = 0;
            while (seed < f.rotation.rows() && f.rotation(seed, j) == Complex{})
                ++seed;
            require(seed < f.rotation.rows());
            if (g.permutes) {
                const bool odd = f.rotation(a[seed], j) == -f.rotation(seed, j);
                if (odd && g.modulus % 2)
                    return false;
                q[j] = odd ? g.modulus / 2 : 0;
                for (int i = 0; i < f.rotation.rows(); ++i)
                    if (f.rotation(a[i], j) != (odd ? -f.rotation(i, j) : f.rotation(i, j)))
                        return false;
            } else {
                q[j] = a[seed];
                for (int i = 0; i < f.rotation.rows(); ++i)
                    if (a[i] != a[seed] && f.rotation(i, j) != Complex{})
                        return false;
            }
        }
    }
    return true;
}
} // namespace

void resolve_frame(const LocalSystem &s, LocalFrame &f, int site, const Actions &actions,
                   std::vector<InternalSector> &sectors) {
    if (already_diagonal(f, site, actions, sectors))
        return;
    int d = s.dimension();
    auto mag = magnetization(s, actions, site);
    bool coupled = !f.coupled_spins.empty() && !mag.empty();
    std::map<int, Labels> diagonal;
    for (int i = 0; i < int(mag.size()); ++i) {
        Labels row;
        for (const auto &g : actions) {
            if (g.permutes && !g.physical)
                coupled = false;
            row.push_back(g.permutes ? 0 : g.local[site][i]);
        }
        if (!diagonal.emplace(mag[i], row).second && diagonal.at(mag[i]) != row)
            coupled = false;
    }
    Groups groups;
    Matrix u = joint_basis(site, d, actions, mag, groups);
    Levels levels;
    if (coupled) {
        levels = spin_levels(f, groups, u, actions, diagonal);
    } else {
        for (auto &[q, cols] : groups) {
            Matrix block = u(Eigen::placeholders::all, cols);
            LocalFrame part;
            diagonalize(block.adjoint() * s.h0 * block, part);
            Matrix v = block * part.rotation;
            for (int i = 0; i < int(cols.size()); ++i)
                levels.push_back(
                    {part.energies[i].real(), -1, mag.empty() ? 0 : q.back(), q, v.col(i)});
        }
    }
    require(int(levels.size()) == d);
    std::stable_sort(levels.begin(), levels.end(),
                     [](const auto &a, const auto &b) { return a.energy < b.energy; });
    LocalFrame frame;
    frame.retained = f.retained;
    frame.energies.resize(d);
    frame.rotation.resize(d, d);
    for (auto &c : sectors)
        c.charges[site].resize(d);
    for (int i = 0; i < d; ++i) {
        auto &level = levels[i];
        frame.rotation.col(i) = level.v;
        frame.energies[i] = level.energy;
        if (!mag.empty())
            frame.twice_m.push_back(level.m);
        if (coupled) {
            // Repeated copies can mix distinct intermediate coupling paths.
            Labels path(s.spins.size(), -1);
            path.front() = s.spins.front().twice_spin;
            path.back() = level.j;
            frame.coupled_spins.push_back(std::move(path));
        }
        for (size_t j = 0; j < actions.size(); ++j)
            sectors[j].charges[site][i] = level.q[j];
    }
    const auto &r = frame.rotation;
    Real tol = 4096 * std::numeric_limits<Real>::epsilon() * d;
    require((r.adjoint() * r - Matrix::Identity(d, d)).norm() <= tol);
    require((s.h0 * r - r * frame.energies.asDiagonal()).norm() <= tol * s.h0.norm());
    Real width = (f.energies[d - 1] - f.energies[0]).real();
    for (int i = 0; i < d; ++i) {
        require(std::abs(f.energies[i] - frame.energies[i]) <= tol * width);
        if (!i)
            continue;
        auto retained = [&](int x) {
            return std::binary_search(f.retained.begin(), f.retained.end(), x);
        };
        if (i == 1 || retained(i - 1) != retained(i))
            require((frame.energies[i] - frame.energies[i - 1]).real() >
                    std::max(Real(1e-13L), tol * 2) * width);
    }
    for (size_t j = 0; j < actions.size(); ++j) {
        auto &g = actions[j];
        auto &a = g.local[site];
        for (int k = 0; k < d; ++k) {
            int q = sectors[j].charges[site][k];
            if (g.permutes) {
                auto z = phase(q, g.modulus);
                for (int i = 0; i < d; ++i)
                    require(std::abs(r(i, k) - z * r(a[i], k)) <= tol);
            } else
                for (int i = 0; i < d; ++i)
                    if (q != a[i])
                        require(std::abs(r(i, k)) <= tol);
        }
    }
    f = std::move(frame);
}
} // namespace glc::local_detail
