#include "representations.hpp"
#include "exact_dyadic.hpp"
#include "finite_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

namespace glc::local_detail {
namespace {
using detail::ExactElement;
using Packet = RepresentationPlan::Packet;
using Kind = InternalAction::Kind;
using Key = std::vector<int>;

void check(bool ok, const std::string &message) {
    if (!ok)
        throw std::invalid_argument("internal_symmetry " + message);
}
bool zero(const ExactElement &x) {
    return !x.re.mantissa && !x.im.mantissa;
}

// A nonzero minor in this field certifies a nonzero minor over the
// Gaussian dyadics. A deficient modular rank is always inconclusive.
// 65537 is prime, and 256^2 = -1 in this field.
constexpr int prime = 65537;
int mul(int a, int b) {
    return int(int64_t(a) * b % prime);
}
int power(int a, int n) {
    int x = 1;
    for (; n; n >>= 1, a = mul(a, a))
        if (n & 1)
            x = mul(x, a);
    return x;
}
int reduce(Real x) {
    const detail::ExactDyadic v(x);
    int m = (v.mantissa % prime).convert_to<int>();
    return mul((m + prime) % prime, power(2, (v.exponent % (prime - 1) + prime - 1) % (prime - 1)));
}
int reduce(Complex z) {
    return (reduce(z.real()) + mul(256, reduce(z.imag()))) % prime;
}

// Never certify a symmetry by a floating-point residual. Include all
// products on one oriented support *before* testing commutation.
bool unitary(const Matrix &u) {
    for (int i = 0; i < u.cols(); ++i)
        for (int j = 0; j < u.cols(); ++j) {
            ExactElement sum(Complex(i == j ? -1 : 0));
            for (int k = 0; k < u.rows(); ++k) {
                ExactElement z(std::conj(u(k, i)));
                z.multiply(u(k, j));
                sum.add(z);
            }
            if (!zero(sum))
                return false;
        }
    return true;
}
bool commutes(const Matrix &u, const Matrix &h) {
    for (int i = 0; i < h.rows(); ++i)
        for (int j = 0; j < h.cols(); ++j) {
            ExactElement sum(0);
            for (int k = 0; k < h.cols(); ++k) {
                ExactElement a(u(i, k)), b(-h(i, k));
                a.multiply(h(k, j));
                b.multiply(u(k, j));
                sum.add(a);
                sum.add(b);
            }
            if (!zero(sum))
                return false;
        }
    return true;
}

bool commutes(const Matrix &a, const Matrix &b, const FactoredOperator &op) {
    int d = a.rows(), e = b.rows();
    for (int j = 0; j < d * e; ++j) {
        std::vector<ExactElement> column(d * e, ExactElement(0));
        for (const auto &f : op.factors) {
            auto apply = [&](Complex c, const Matrix &l, const Matrix &r, const Matrix &x,
                             const Matrix &y) {
                for (int k = 0; k < d; ++k)
                    if (l(k, j % d) != Complex{})
                        for (int t = 0; t < e; ++t)
                            if (r(t, j / d) != Complex{}) {
                                ExactElement v(c);
                                v.multiply(l(k, j % d));
                                v.multiply(r(t, j / d));
                                for (int p = 0; p < d; ++p)
                                    if (x(p, k) != Complex{})
                                        for (int q = 0; q < e; ++q)
                                            if (y(q, t) != Complex{}) {
                                                auto z = v;
                                                z.multiply(x(p, k));
                                                z.multiply(y(q, t));
                                                column[p + d * q].add(z);
                                            }
                            }
            };
            apply(f.c, f.left, f.right, a, b);
            apply(-f.c, a, b, f.left, f.right);
        }
        for (auto &v : column)
            if (!zero(v))
                return false;
    }
    return true;
}

using Actions = std::vector<Matrix>;
// Restrict the original actions only to entire invariant coordinate
// spaces. Union all nonzero matrix entries, including the full support of
// each reported eigenvector. Overestimating a representation is safe.
void packets(RepresentationPlan &p, const LocalFrame &f, const Matrix &h, const Actions &actions) {
    int d = h.rows();
    Key parent(d);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i)
            i = parent[i];
        return i;
    };
    Key which(d, -1);
    for (int j = 0; j < d; ++j) {
        for (int i = 0; i < d; ++i) {
            if (h(i, j) != Complex{})
                parent[root(i)] = root(j);
            for (auto &a : actions)
                if (a(i, j) != Complex{})
                    parent[root(i)] = root(j);
            if (f.rotation(i, j) != Complex{}) {
                if (which[j] >= 0)
                    parent[root(i)] = root(which[j]);
                which[j] = i;
            }
        }
        check(which[j] >= 0, "empty local eigenvector");
    }
    auto &blocks = p.packets.emplace_back();
    auto &assignment = p.packet_of.emplace_back(d);
    for (int k = 0; k < d; ++k)
        if (root(k) == k) {
            auto &block = blocks.emplace_back();
            auto &raw = block.raw;
            for (int i = 0; i < d; ++i) {
                if (root(i) == k)
                    raw.push_back(i);
                if (root(which[i]) == k) {
                    assignment[i] = int(blocks.size() - 1);
                    block.levels.push_back(i);
                }
            }
            check(raw.size() == block.levels.size(), "incomplete invariant space");
            for (auto &a : actions) {
                auto &g = block.matrices.emplace_back();
                for (int i : raw)
                    for (int j : raw)
                        g.push_back(reduce(a(i, j)));
            }
        }
}

// Close the simultaneous action, never each site separately. Retain just
// the traces on complete invariant local spaces after verifying closure.
Matrix exact_product(const Matrix &a, const Matrix &b) {
    const int d = a.rows();
    Matrix result(d, d);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j) {
            ExactElement z(0);
            for (int k = 0; k < d; ++k)
                if (a(i, k) != Complex{} && b(k, j) != Complex{}) {
                    ExactElement t(a(i, k));
                    t.multiply(b(k, j));
                    z.add(t);
                }
            auto v = z.rounded();
            check(z.re == detail::ExactDyadic(v.real()) && z.im == detail::ExactDyadic(v.imag()),
                  "group product not exactly representable");
            result(i, j) = v;
        }
    return result;
}
void characters(RepresentationPlan &p, const std::vector<Actions> &actions, long double used,
                std::size_t budget) {
    long double bytes = 128, multiply = 0, compare = 0, work = 16000000;
    for (auto &site : actions) {
        long double d = site.front().rows();
        bytes += d * d * sizeof(Complex) + 128 + 32 * d;
        multiply += d * d * d;
        compare += d * d;
    }
    auto reserve = [&](size_t stored) {
        if (used + 65536.L + (stored + 1) * bytes > budget)
            throw std::length_error("finite group exceeds max_support_workspace_bytes");
    };
    reserve(0);
    std::vector<Actions> group(1);
    for (auto &site : actions) {
        int d = site.front().rows();
        group.front().push_back(Matrix::Identity(d, d));
    }
    for (size_t i = 0; i < group.size(); ++i)
        for (size_t g = 0; g < p.generators.size(); ++g) {
            reserve(group.size());
            work -= multiply + compare * group.size();
            if (work < 0)
                throw std::length_error("finite group verification work limit");
            Actions next;
            for (size_t s = 0; s < actions.size(); ++s)
                next.push_back(exact_product(actions[s][g], group[i][s]));
            if (std::find(group.begin(), group.end(), next) == group.end()) {
                if (group.size() >= 128)
                    throw std::length_error("finite group exceeds 128 elements");
                group.push_back(std::move(next));
            }
        }
    p.group_order = group.size();
    for (size_t s = 0; s < actions.size(); ++s)
        for (auto &packet : p.packets[s]) {
            packet.characters.reserve(group.size());
            for (auto &word : group) {
                ExactElement trace(0);
                for (int j : packet.raw)
                    trace.add(ExactElement(word[s](j, j)));
                // Finite group characters are algebraic integers. Here all
                // matrix entries are Gaussian dyadics, so both parts
                // must be ordinary integers. Check without rounding.
                auto integer = [&](const detail::ExactDyadic &x) {
                    auto y = x.rounded();
                    check(std::abs(y) <= packet.raw.size() && std::trunc(y) == y &&
                              x == detail::ExactDyadic(y),
                          "nonintegral finite group trace");
                    return int(y);
                };
                packet.characters.emplace_back(integer(trace.re), integer(trace.im));
            }
        }
}

// Sum conjugate(chi_A) chi_B over the certified group. Products of
// characters propagate tensor products without expanding the states.
bool disjoint_characters(const RepresentationPlan &plan, const std::vector<Site> &sites,
                         const Key &a, const Key &b) {
    using boost::multiprecision::cpp_int;
    cpp_int sum = 0, imag = 0;
    for (size_t g = 0; g < plan.group_order; ++g) {
        cpp_int re = 1, im = 0;
        auto times = [&](int x, int y) {
            cpp_int next = re * x - im * y;
            im = im * x + re * y;
            re = std::move(next);
        };
        for (size_t i = 0; i < sites.size(); ++i) {
            auto &packets = plan.packets[sites[i].basis];
            auto [x, y] = packets.at(a[i]).characters[g];
            auto [u, v] = packets.at(b[i]).characters[g];
            times(x, -y);
            times(u, v);
            if (re == 0 && im == 0)
                break;
        }
        sum += re;
        imag += im;
    }
    if (imag != 0 || sum < 0 || sum % plan.group_order != 0)
        throw std::logic_error("invalid character inner product");
    return sum == 0;
}

void prepare_actions(RepresentationPlan &p, const CompiledModel &c,
                     const InternalSymmetry &settings, const Supports &terms,
                     const std::vector<Matrix> &onsite, std::size_t budget) {
    const auto &sites = c.model.sites;
    const auto count = settings.generators.size();
    long double bytes = 0, work = 0;
    for (auto &s : sites) {
        long double d = s.dimension();
        bytes += count * d * d * (sizeof(Complex) + sizeof(int) + 16);
        work += count * d * d * d * 4;
    }
    for (auto &[ends, op] : terms) {
        long double d =
            static_cast<long double>(op.left_dimension()) * op.factors.front().right.rows();
        work += 2 * count * op.factors.size() * d * d * d;
        // A sum of five binary factors per term can span the full exponent range.
        if (bytes + 65536.L * (1 + d) > budget)
            throw std::length_error("intertwiner verification exceeds max_support_workspace_bytes");
    }
    if (bytes + 65536.L > budget)
        throw std::length_error("intertwiner verification exceeds max_support_workspace_bytes");
    if (work > 300000000.L)
        throw std::length_error("intertwiner verification work limit");
    std::vector<Actions> actions(sites.size());
    for (const auto &gen : settings.generators) {
        check(gen.local.size() == sites.size() && !gen.name.empty() && !gen.modulus &&
                  std::find(p.generators.begin(), p.generators.end(), gen.name) ==
                      p.generators.end(),
              "intertwiner needs unique names, complete local maps and no modulus");
        p.generators.push_back(gen.name);
        for (int i = 0; i < int(sites.size()); ++i) {
            const auto &s = sites[i];
            const auto &a = gen.local[i];
            const int d = s.dimension();
            auto what = gen.name + " on block " + std::to_string(i);
            auto &u = actions[i].emplace_back();
            if (a.kind == Kind::unitary) {
                u = a.unitary;
                check(a.values.empty() && u.rows() == d && u.cols() == d && u.allFinite() &&
                          unitary(u),
                      what + " requires exact unitarity");
            } else {
                check(!a.unitary.size() && (a.kind != Kind::identity || a.values.empty()),
                      what + " malformed action");
                auto index = physical_permutation(s, a);
                u = Matrix::Zero(d, d);
                for (int j = 0; j < d; ++j)
                    u(index[j], j) = 1;
            }
            check(commutes(u, s.h0), what + " failed on H0");
            check(commutes(u, onsite[i]) && commutes(u, s.v),
                  what + " failed on weak onsite Hamiltonian");
        }
        for (const auto &t : c.model.products)
            if (t.a == t.b && t.delta == Cell{} && t.coefficient != Complex{}) {
                const auto &ops = sites[t.a].operators;
                const auto &u = actions[t.a].back();
                check(commutes(u, ops.at(t.left)) && commutes(u, ops.at(t.right)),
                      gen.name + " unverified onsite product");
            }
        for (const auto &[ends, op] : terms) {
            int a = ends[0].basis, b = ends[1].basis;
            check(commutes(actions[a].back(), actions[b].back(), op),
                  gen.name + " failed on interaction " + std::to_string(a) + " -> " +
                      std::to_string(b));
        }
    }
    for (size_t i = 0; i < sites.size(); ++i)
        packets(p, c.frames[i], sites[i].h0, actions[i]);
    if (settings.mode == InternalSymmetry::Mode::characters)
        characters(p, actions, bytes, budget);
}

// Test injectivity of X -> (B_g X - X A_g)_g. Stream rows, keeping
// at most one pivot per unknown. The rank is computed in the field,
// independently of the amplitudes in the numerical Bloch calculation.
using Product = std::vector<const Packet *>;
int element(const Product &factors, int g, int i, int j) {
    int value = 1;
    for (auto part : factors) {
        int d = part->levels.size();
        value = mul(value, part->matrices[g][(i % d) * d + j % d]);
        if (!value)
            break;
        i /= d;
        j /= d;
    }
    return value;
}
bool separated(const RepresentationPlan &plan, const std::vector<Site> &sites, const Key &ka,
               const Key &kb, RepresentationCheck &info, std::size_t bytes, std::size_t &work) {
    Product a, b;
    int na = 1, nb = 1;
    auto stop = [&]() {
        info.limited = true;
        return false;
    };
    if (plan.group_order) {
        if (sites.size() > work / plan.group_order / 2 || bytes < 2048 + 128 * sites.size())
            return stop();
        work -= sites.size() * plan.group_order * 2;
        return disjoint_characters(plan, sites, ka, kb);
    }
    for (size_t i = 0; i < sites.size(); ++i) {
        auto &packets = plan.packets[sites[i].basis];
        auto &x = packets.at(ka[i]), &y = packets.at(kb[i]);
        if (x.levels.size() > 256u / na || y.levels.size() > 256u / nb)
            return stop();
        na *= int(x.levels.size());
        nb *= int(y.levels.size());
        a.push_back(&x);
        b.push_back(&y);
    }
    const int width = na * nb;
    if (width > 256 || (width + 2ULL) * (width * sizeof(int) + 64) + sites.size() * 64 > bytes)
        return stop();
    info.peak_rank_columns = std::max(info.peak_rank_columns, size_t(width));
    std::vector<Key> pivots(width);
    int rank = 0;
    for (int g = 0; g < int(plan.generators.size()); ++g)
        for (int j = 0; j < na; ++j)
            for (int i = 0; i < nb; ++i) {
                auto cost = size_t(width) * (width + 2 * sites.size());
                if (work < cost)
                    return stop();
                work -= cost;
                Key row(width);
                for (int k = 0; k < nb; ++k)
                    row[j * nb + k] = element(b, g, i, k);
                for (int k = 0; k < na; ++k)
                    row[k * nb + i] = (row[k * nb + i] + prime - element(a, g, k, j)) % prime;
                for (int k = 0; k < width; ++k)
                    if (row[k]) {
                        int z = row[k];
                        auto &pivot = pivots[k];
                        if (pivot.empty()) {
                            int inverse = power(z, prime - 2);
                            for (int t = k; t < width; ++t)
                                row[t] = mul(inverse, row[t]);
                            pivot = std::move(row);
                            if (++rank == width)
                                return true;
                            break;
                        }
                        for (int t = k; t < width; ++t)
                            row[t] = (row[t] + prime - mul(z, pivot[t])) % prime;
                    }
            }
    return false;
}
// Use exact physical scalar couplings, rather than inferring spin from
// energy multiplicities or floating commutators with ladder matrices.
void prepare_spin(RepresentationPlan &p, const CompiledModel &c, std::size_t budget) {
    using Axis = std::pair<int, int>;
    std::vector<std::map<std::string, Axis>> axes;
    p.su2 = true;
    p.generators = {"total_spin"};
    for (size_t i = 0; i < c.model.sites.size(); ++i) {
        const auto &s = c.model.sites[i];
        auto where = "su2 on block " + std::to_string(i);
        check(s.reference.has_value() && s.spins.size() >= 2,
              where + " requires a physical spin block");
        const auto &r = *s.reference;
        if (static_cast<long double>(s.h0.size()) * (5 + 3 * s.spins.size()) * sizeof(Complex) >
            budget)
            throw std::length_error("su2 verification exceeds max_support_workspace_bytes");
        for (auto &atom : s.spins) {
            auto &h = atom.onsite;
            check(atom.spin_field(r.field, r.mu_b).isZero(0) &&
                      (!h.size() || h == h(0, 0).real() * Matrix::Identity(h.rows(), h.cols())),
                  where + " needs scalar onsite terms");
        }
        auto scalar = [&](auto &bonds) {
            for (const auto &b : bonds)
                check(b.exchange == b.exchange(0, 0) * Tensor::Identity(),
                      where + " needs scalar internal exchanges");
        };
        scalar(r.bonds);
        scalar(r.weak_bonds);
        Block block{s.spins, r.bonds, r.weak_bonds};
        auto original = block.compile(r.field, r.mu_b, s.dimension());
        check(s.h0 == original.h0 && s.v == original.v,
              where + " inconsistent physical reference or weak term");
        auto &index = axes.emplace_back();
        for (int a = 0; a < int(s.spins.size()); ++a)
            for (int k = 0; k < 3; ++k) {
                auto key = LocalSystem::spin_name(a, k);
                check(s.operators.contains(key) &&
                          s.operators.at(key) == original.operators.at(key),
                      where + " needs unmodified constituent spin matrices");
                index.emplace(key, Axis{a, k});
            }

        const auto &f = c.frames[i];
        const bool dimer = !f.total_spin.empty();
        check(dimer || !f.coupled_spins.empty(), where + " requires a verified total-spin frame");
        auto &packets = p.packets.emplace_back();
        auto &assignment = p.packet_of.emplace_back(s.dimension());
        // Keep all copies of a repeated (E,J), and check completeness in M.
        std::map<std::pair<Real, int>, int> labels;
        std::vector<Key> counts;
        for (int j = 0; j < s.dimension(); ++j) {
            int spin = dimer ? 2 * f.total_spin[j] : f.coupled_spins[j].back();
            int m = dimer ? 2 * f.magnetic_number[j] : f.twice_m[j];
            check(spin >= 0 && std::abs(m) <= spin && !((spin - m) % 2),
                  where + " invalid spin label");
            auto [it, fresh] =
                labels.emplace(std::make_pair(f.energies[j].real(), spin), int(labels.size()));
            if (fresh) {
                packets.emplace_back().twice_j = spin;
                counts.emplace_back(spin + 1);
            }
            int id = it->second;
            packets[id].levels.push_back(j);
            assignment[j] = id;
            ++counts[id][(spin - m) / 2];
        }
        for (auto &v : counts)
            check(v.front() &&
                      std::all_of(v.begin(), v.end(), [&](int x) { return x == v.front(); }),
                  where + " incomplete spin multiplet");
        check(packets.at(assignment[0]).twice_j == 0, where + " requires a singlet reference");
    }

    // Products can be supplied explicitly, in either orientation. Match
    // coefficients per constituent pair and cell before any matrix rotation.
    using Link = std::tuple<int, int, int, int, Cell>;
    std::map<Link, std::array<detail::ExactDyadic, 9>> tensor;
    if (c.model.products.size() > budget / 8192)
        throw std::length_error("su2 interaction verification exceeds max_support_workspace_bytes");
    for (auto &v : c.model.products) {
        if (v.coefficient == Complex{})
            continue;
        check(v.coefficient.imag() == 0 && axes[v.a].contains(v.left) &&
                  axes[v.b].contains(v.right) && (v.a != v.b || v.delta != Cell{}),
              "su2 needs real interblock spin products");
        auto [a, k] = axes[v.a].at(v.left);
        auto [b, l] = axes[v.b].at(v.right);
        Link key{v.a, a, v.b, b, v.delta}, back{v.b, b, v.a, a, Cell{} - v.delta};
        if (back < key) {
            key = back;
            std::swap(k, l);
        }
        tensor[key][3 * k + l] += detail::ExactDyadic(v.coefficient.real());
    }
    for (auto &[key, t] : tensor)
        for (int i = 1; i < 9; ++i)
            check(i % 4 ? !t[i].mantissa : t[i] == t[0], "su2 failed on anisotropic interaction");
}

} // namespace

void verify_representations(CompiledModel &m, const InternalSymmetry &settings,
                            const Supports &terms, const std::vector<Matrix> &onsite,
                            std::size_t budget) {
    using Mode = InternalSymmetry::Mode;
    const bool automatic = settings.mode == Mode::automatic;
    if (automatic) {
        // A generic matrix basis, even with the right multiplicities,
        // cannot establish the action of physical spin rotations.
        for (size_t i = 0; i < m.frames.size(); ++i) {
            const auto &f = m.frames[i];
            if (!m.model.sites[i].reference || (f.total_spin.empty() && f.coupled_spins.empty()))
                return;
        }
    }
    auto plan = std::make_shared<RepresentationPlan>();
    if (automatic || settings.mode == Mode::su2) {
        // Only a complete proof is published. Declining this optional
        // candidate must leave previously verified charges intact.
        try {
            prepare_spin(*plan, m, budget);
        } catch (const std::invalid_argument &e) {
            if (!automatic)
                throw;
            ++m.rejected_internal[e.what()];
            return;
        } catch (const std::length_error &e) {
            if (!automatic)
                throw;
            ++m.rejected_internal[e.what()];
            return;
        }
    } else {
        prepare_actions(*plan, m, settings, terms, onsite, budget);
    }
    m.representations = std::move(plan);
}

bool RepresentationCheck::prove(const CompiledModel &m, const std::vector<Site> &sites, int sectors,
                                std::size_t budget) {
    if (!m.representations || !sectors)
        return false;
    auto &plan = *m.representations;
    Real high = 0;
    for (auto s : sites) {
        auto &f = m.frames[s.basis];
        for (int i : f.retained)
            high = std::max(high, (f.energies[i] - f.energies[0]).real());
    }
    constexpr Real margin = representation_window;
    const Real cutoff = sectors * high * (1 + 2 * margin);
    if (!std::isfinite(cutoff))
        return false;
    auto stop = [&]() {
        limited = true;
        return false;
    };
    // Tuple = energy, grade, invariant product enclosing the eigenspace.
    using Entry = std::tuple<Real, int, Key>;
    const auto cap = budget / 2 / (sizeof(Entry) + 128 + 2 * sites.size() * sizeof(int));
    if (cap < 4)
        return stop();
    std::set<Entry> prev;
    prev.emplace(0, 0, plan.su2 ? Key{0} : Key{});
    size_t work = 262144;
    for (auto s : sites) {
        std::set<Entry> next;
        auto &f = m.frames[s.basis];
        for (int j = 0; j < f.energies.size(); ++j) {
            auto gap = (f.energies[j] - f.energies[0]).real();
            if (!std::isfinite(gap) || (j && gap <= 0))
                return false;
            bool kept = std::binary_search(f.retained.begin(), f.retained.end(), j);
            for (auto &[energy, grade, key] : prev) {
                if (!work-- || prev.size() + next.size() + 3 > cap)
                    return stop();
                if (energy + gap > cutoff)
                    continue;
                int target = !j ? grade : kept && grade < sectors ? grade + 1 : 3;
                int index = plan.packet_of[s.basis][j];
                if (plan.su2) {
                    const int a = key.front(), b = plan.packets[s.basis][index].twice_j;
                    for (int spin = std::abs(a - b); spin <= a + b; spin += 2) {
                        if (!work-- || prev.size() + next.size() + 3 > cap)
                            return stop();
                        next.emplace(energy + gap, target, Key{spin});
                    }
                } else {
                    auto product = key;
                    product.push_back(index);
                    next.emplace(energy + gap, target, std::move(product));
                }
            }
        }
        peak_entries = std::max(peak_entries, prev.size() + next.size());
        prev = std::move(next);
    }
    size_t elimination = 64000000;
    // Every cross-grade pair in the near-energy window must pass.
    for (auto it = prev.begin(); it != prev.end(); ++it) {
        const auto &[e, g, a] = *it;
        for (auto jt = std::next(it); jt != prev.end(); ++jt) {
            const auto &[f, h, b] = *jt;
            if (f - e > margin * f)
                break;
            if (!work--)
                return stop();
            if (g == h)
                continue;
            ++comparisons;
            if (a == b ||
                (!plan.su2 && !separated(plan, sites, a, b, *this, budget / 2, elimination)))
                return false;
        }
    }
    return comparisons > 0;
}
} // namespace glc::local_detail
