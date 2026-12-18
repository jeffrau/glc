#include "pair_target.hpp"
#include "pair_layout.hpp"
#include "pair_series.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace glc {
namespace {
using Hops = std::map<HoppingKey, Complex>;
using Interactions = std::map<PairKey, Complex>;
using Interval = PairSpectrum::Interval;
constexpr Real pi = std::numbers::pi_v<Real>;

Vec3 vector_of(Cell d) {
    return Vec3(d[0], d[1], d[2]);
}
Complex phase(Vec3 q, Vec3 displacement) {
    return std::polar(Real(1), 2 * pi * q.dot(displacement));
}
int radius(Cell d) {
    return std::max({std::abs(d[0]), std::abs(d[1]), std::abs(d[2])});
}

void validate_cell(Cell d, int dim) {
    // Leave room for composing a hop with a relative site displacement.
    for (int i = 0; i < 3; ++i)
        if ((i >= dim && d[i] != 0) ||
            std::abs(static_cast<long long>(d[i])) > std::numeric_limits<int>::max() / 4)
            throw std::invalid_argument("invalid cell in pair spectrum");
}
Complex evaluate(const std::vector<Complex> &c, std::size_t known, int order, Real lambda) {
    if (c.size() != known + 1)
        throw std::invalid_argument("inconsistent saved pair or hopping order");
    Complex value = 0;
    for (int n = order; n >= 0; --n)
        value = lambda * value + c[n];
    if (!std::isfinite(std::abs(value)))
        throw std::invalid_argument("nonfinite evaluated pair or hopping coefficient");
    return value;
}

Vec3 pair_center(const pair_detail::Layout &m, PairType t) {
    return (m.atoms[t.a].position + m.atoms[t.b].position + vector_of(t.relative)) / 2;
}

// Each row of this matrix is one power of lambda, each column a probe.
// Keeping the full support here makes the integrated series independent of R.
using Amplitudes = std::map<PairType, Matrix>;
Amplitudes fourier(const pair_detail::Layout &m, const GroundResult &ground,
                   const PairInteraction &pairs, Vec3 q, int order) {
    const int count = pairs.transitions.size();
    if (int(ground.transitions.size()) != count || !q.allFinite())
        throw std::invalid_argument("inconsistent pair probes or momentum");
    Amplitudes f;
    for (int j = 0; j < count; ++j) {
        const auto &positions = ground.transitions[j].positions;
        for (const auto &[key, c] : pairs.transitions[j]) {
            auto t = key.row;
            validate_cell(key.displacement, m.dimension);
            validate_cell(t.relative, m.dimension);
            if (!valid_pair_type(m, t) || key.component < 0 ||
                key.component >= int(positions.size()) || c.size() != pairs.order + 1)
                throw std::invalid_argument("invalid pair transition key or order");
            auto z = phase(q, positions[key.component] + vector_of(key.displacement) -
                                  pair_center(m, t));
            auto &a = f.try_emplace(t, Matrix::Zero(order + 1, count)).first->second;
            for (int n = 0; n <= order; ++n)
                a(n, j) += z * c[n];
            if (!a.allFinite())
                throw std::invalid_argument("nonfinite pair transition");
        }
    }
    return f;
}

std::vector<Matrix> convolve(const Amplitudes &f, int order, int probes, Real sites) {
    std::vector<Matrix> series(order + 1, Matrix::Zero(probes, probes));
    for (const auto &[type, a] : f)
        for (int n = 0; n <= order; ++n)
            for (int k = std::max(0, n + 1 - int(a.rows())); k <= n && k < a.rows(); ++k)
                series[n].noalias() += a.row(k).adjoint() * a.row(n - k) / sites;
    return series;
}

struct Evaluated {
    std::map<PairType, Matrix> sources;
    Hops h;
    Hops single;
    Matrix single_sources;
    std::map<ConversionKey, Complex> conversion;
    Interactions v;
    int support = 0;
};
Evaluated evaluate_blocks(const pair_detail::Layout &m, const PairResult &r, int order, Real lambda,
                          bool coefficient = false) {
    Evaluated out;
    const int b = m.atoms.size();
    auto known = r.pairs.order;
    auto check_adjoint = [&](const auto &table, const auto &reverse, const auto &c) {
        if (c.size() != known + 1)
            throw std::invalid_argument("inconsistent saved pair or hopping order");
        auto partner = table.find(reverse);
        if (partner == table.end() || partner->second.size() != c.size())
            throw std::invalid_argument("missing conjugate in pair spectrum input");
        for (std::size_t i = 0; i < c.size(); ++i)
            if (!std::isfinite(std::abs(c[i])) ||
                std::abs(c[i] - std::conj(partner->second[i])) > 1e-9L * (1 + std::abs(c[i])))
                throw std::invalid_argument("non-Hermitian pair spectrum input");
    };

    for (int i = 0; i < b; ++i) {
        if (!r.ground.hopping.contains({i, i, {}}))
            throw std::invalid_argument(
                "pair spectrum needs a level-one hopping block on every site");
    }
    for (const auto &[key, c] : r.ground.hopping) {
        validate_cell(key.displacement, m.dimension);
        if (key.a < 0 || key.b < 0 || key.a >= b || key.b >= b)
            throw std::invalid_argument("invalid one-particle flavor in pair spectrum");
        check_adjoint(r.ground.hopping, HoppingKey{key.b, key.a, Cell{} - key.displacement}, c);
        Complex value = coefficient ? c.at(order) : evaluate(c, known, order, lambda);
        if (value != Complex{})
            out.h.emplace(key, value);
    }
    if (auto &joint = r.pairs.coupled) {
        for (int i = 0; i < b; ++i)
            if (!joint->single.contains({i, i, {}}))
                throw std::invalid_argument("missing coupled single diagonal");
        for (const auto &[key, c] : joint->single) {
            if (key.a < 0 || key.a >= b || key.b < 0 || key.b >= b)
                throw std::invalid_argument("invalid coupled single index");
            validate_cell(key.displacement, m.dimension);
            check_adjoint(joint->single, HoppingKey{key.b, key.a, Cell{} - key.displacement}, c);
            out.single.emplace(key, evaluate(c, known, order, lambda));
        }
        for (const auto &[key, c] : joint->conversion) {
            validate_cell(key.displacement, m.dimension);
            validate_cell(key.row.relative, m.dimension);
            if (!valid_pair_type(m, key.row) || key.single < 0 || key.single >= b)
                throw std::invalid_argument("invalid coupled conversion");
            auto value = evaluate(c, known, order, lambda);
            if (value != Complex{}) {
                out.conversion.emplace(key, value);
                out.support = std::max(out.support, radius(key.row.relative));
            }
        }
    }
    for (const auto &[key, c] : r.pairs.coefficients) {
        validate_cell(key.displacement, m.dimension);
        for (auto t : {key.row, key.column}) {
            validate_cell(t.relative, m.dimension);
            if (!valid_pair_type(m, t))
                throw std::invalid_argument("invalid unordered pair in pair spectrum");
        }
        check_adjoint(r.pairs.coefficients, PairKey{key.column, key.row, Cell{} - key.displacement},
                      c);
        Complex value = coefficient ? c.at(order) : evaluate(c, known, order, lambda);
        if (value != Complex{}) {
            out.v.emplace(key, value);
            out.support =
                std::max({out.support, radius(key.row.relative), radius(key.column.relative)});
        }
    }
    return out;
}

// In the single-particle cell gauge the basis phases cancel from eigenvalues.
// Derivative bounds then depend only on integer hopping translations.
std::vector<Real> bands(const Hops &h, int b, Vec3 k) {
    Matrix a = Matrix::Zero(b, b);
    for (const auto &[key, t] : h)
        a(key.a, key.b) += t * phase(k, vector_of(key.displacement));
    if (b == 1)
        return {checked_real(a(0, 0), "pair continuum")};
    Eigen::SelfAdjointEigenSolver<Matrix> eig(a, Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success)
        throw std::runtime_error("pair continuum eigensolver failed");
    return {eig.eigenvalues().data(), eig.eigenvalues().data() + b};
}

std::vector<Interval> merge(std::vector<Interval> intervals, Real tol) {
    std::sort(intervals.begin(), intervals.end());
    std::vector<Interval> result;
    for (auto v : intervals) {
        if (result.empty() || v[0] > result.back()[1] + tol)
            result.push_back(v);
        else
            result.back()[1] = std::max(result.back()[1], v[1]);
    }
    return result;
}

struct Range {
    Real low = std::numeric_limits<Real>::infinity(), high = -std::numeric_limits<Real>::infinity();
    Vec3 lo_at = Vec3::Zero(), hi_at = Vec3::Zero();
    void sample(Real e, Vec3 k) {
        if (e < low) {
            low = e;
            lo_at = k;
        }
        if (e > high) {
            high = e;
            hi_at = k;
        }
    }
};

bool same_energy(Real a, Real b) {
    return std::abs(a - b) <= 1e-13L * std::max(std::abs(a), std::abs(b));
}

// With several bare gaps, first diagonalize the hopping inside each
// degenerate one-particle subspace. Only pairs with the requested sum of
// gaps belong to the continuum of that shell. Empty gaps mean all bands.
void continuum(const pair_detail::Layout &m, const Hops &h, Vec3 q, PairSpectrum &out, Real tol,
               const std::vector<Real> &gaps = {}, Real shell = 0) {
    const int b = m.atoms.size(), dim = m.dimension, mesh = out.mesh;
    std::vector<Real> levels, bare;
    std::vector<int> group(b), index(b), sizes;
    std::vector<Hops> blocks;
    for (int i = 0; i < b; ++i) {
        Real e = gaps.empty() ? 0 : gaps[i];
        auto it =
            std::find_if(levels.begin(), levels.end(), [&](Real x) { return same_energy(x, e); });
        group[i] = it - levels.begin();
        if (it == levels.end()) {
            levels.push_back(e);
            blocks.emplace_back();
            sizes.push_back(0);
        }
        index[i] = sizes[group[i]]++;
    }
    if (blocks.size() > 1)
        for (const auto &[key, t] : h)
            if (group[key.a] == group[key.b])
                blocks[group[key.a]][{index[key.a], index[key.b], key.displacement}] = t;
    for (int g = 0; g < int(levels.size()); ++g)
        bare.insert(bare.end(), sizes[g], levels[g]);
    auto energies = [&](Vec3 k) {
        if (blocks.size() == 1)
            return bands(h, b, k);
        std::vector<Real> result;
        for (int g = 0; g < int(levels.size()); ++g) {
            auto part = bands(blocks[g], sizes[g], k);
            result.insert(result.end(), part.begin(), part.end());
        }
        return result;
    };
    std::vector<std::pair<int, int>> channels;
    for (int i = 0; i < b; ++i)
        for (int j = i; j < b; ++j)
            if (same_energy(bare[i] + bare[j], shell))
                channels.emplace_back(i, j);
    const int count = channels.size();
    if (!count)
        throw std::runtime_error("missing bare continuum channel");
    std::vector<Range> fine(count), coarse(count);
    std::size_t points = 1;
    for (int i = 0; i < dim; ++i) {
        if (points > std::size_t(10000000) / mesh)
            throw std::invalid_argument("pair continuum mesh exceeds ten million points");
        points *= mesh;
    }
    for (std::size_t p = 0; p < points; ++p) {
        Vec3 k = Vec3::Zero();
        auto t = p;
        bool nested = true;
        for (int i = 0; i < dim; ++i) {
            int j = t % mesh;
            t /= mesh;
            nested &= j % 2 == 0;
            k[i] = Real(j) / mesh;
        }
        auto x = energies(k), y = energies(q - k);
        int pair = 0;
        for (auto [i, j] : channels) {
            // Both orders of unequal bands sample the same continuous range.
            auto sample = [&](Real e, Vec3 at) {
                fine[pair].sample(e, at);
                if (nested)
                    coarse[pair].sample(e, at);
            };
            sample(x[i] + y[j], k);
            if (i != j)
                sample(x[j] + y[i], q - k);
            ++pair;
        }
    }

    // Weyl's inequality bounds all sorted band drifts by the matrix norm.
    // For the two outer edges, multilinear interpolation of H(k) and H(q-k)
    // plus concavity/convexity of the extremal eigenvalues gives O(mesh^-2).
    std::vector<Real> first(b), second(b);
    for (const auto &[key, t] : h) {
        if (group[key.a] != group[key.b])
            continue;
        Vec3 d = vector_of(key.displacement);
        first[key.a] += std::abs(t) * d.cwiseAbs().sum();
        second[key.a] += std::abs(t) * d.squaredNorm();
    }
    Real linear = 2 * pi * (*std::max_element(first.begin(), first.end())) / mesh;
    Real quadratic = pi * pi * (*std::max_element(second.begin(), second.end())) / mesh / mesh;
    Real floor = fine.front().low - quadratic, ceiling = fine.front().high + quadratic;
    for (const auto &r : fine) {
        floor = std::min(floor, r.low - quadratic);
        ceiling = std::max(ceiling, r.high + quadratic);
    }
    // Refine each sampled edge independently. Crossings can make a sorted band
    // nonsmooth. Classification additionally uses the bounds from the full grid.
    std::vector<Interval> ranges, bounds;
    int pair = 0;
    for (auto [i, j] : channels) {
        auto &r = fine[pair];
        out.mesh_change =
            std::max({out.mesh_change, coarse[pair].low - r.low, r.high - coarse[pair].high});
        bounds.push_back({std::max(floor, r.low - linear), std::min(ceiling, r.high + linear)});
        for (int edge = 0; edge < 2; ++edge) {
            Real step = Real(1) / mesh;
            for (int iter = 0; iter < 38; ++iter) {
                Vec3 origin = edge ? r.hi_at : r.lo_at;
                for (int axis = 0; axis < dim; ++axis)
                    for (int sign : {-1, 1}) {
                        Vec3 k = origin;
                        k[axis] += sign * step;
                        r.sample(energies(k)[i] + energies(q - k)[j], k);
                    }
                if ((origin - (edge ? r.hi_at : r.lo_at)).squaredNorm() == 0)
                    step /= 2;
            }
        }
        ranges.push_back({r.low, r.high});
        ++pair;
    }
    out.continuum = merge(std::move(ranges), tol);
    out.enclosure = merge(std::move(bounds), tol);
}

// Count before allocating. The dimension budget applies before channel projection.
Real box_size(const pair_detail::Layout &m, int cutoff) {
    const std::size_t b = m.atoms.size();
    Real cells = 1;
    for (int j = 0; j < m.dimension; ++j)
        cells *= Real(2) * cutoff + 1;
    Real size = b * (cells - 1) * b / 2;
    for (int a=0;a<int(b);++a)
        for (int c=a;c<int(b);++c) size+=m.allowed(a,c);
    return size;
}

int largest_cutoff(const pair_detail::Layout &m, std::size_t limit) {
    int lo = 0, hi = std::numeric_limits<int>::max() / 4;
    while (lo < hi) {
        int mid = lo + (hi - lo + 1) / 2;
        auto size = box_size(m, mid);
        if (size <= limit && size <= std::numeric_limits<int>::max())
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

// Enumerate unordered pairs including allowed double occupations in shells. Each smaller box is a
// principal submatrix, including all within-cell pairs on different sites.
std::vector<PairType> domain(const pair_detail::Layout &m, int cutoff, std::size_t limit) {
    const int b = m.atoms.size();
    const Real size = box_size(m, cutoff);
    if (size > limit || size > std::numeric_limits<int>::max())
        throw std::invalid_argument("relative box exceeds max_dimension");
    std::vector<PairType> types;
    types.reserve(std::size_t(size));
    int y = m.dimension >= 2 ? cutoff : 0, z = m.dimension == 3 ? cutoff : 0;
    for (int i = 0; i <= cutoff; ++i)
        for (int j = -y; j <= y; ++j)
            for (int k = -z; k <= z; ++k) {
                Cell d{i, j, k};
                if (d < Cell{})
                    continue;
                for (int a = 0; a < int(b); ++a)
                    for (int c = d == Cell{} ? a : 0; c < int(b);
                         ++c)
                        if(d!=Cell{} || m.allowed(a,c)) types.push_back({a, c, d});
            }
    std::stable_sort(types.begin(), types.end(), [](const PairType &a, const PairType &b) {
        return radius(a.relative) < radius(b.relative);
    });
    return types;
}

// Linear combinations of flavor states, optionally restricted to a sublattice
// of the relative coordinate. These options carry no assumption about spin
// symmetry. Verify the invariant subspace and the free tail independently.
struct RelativeChannel {
    PairSeriesOptions options;
    Sparse basis;
    std::vector<int> original;
    Real tolerance = 1e-12L;
    bool keep(const PairType &t) const {
        return options.relative_parity < 0 ||
               std::abs(t.relative[options.relative_axis] % 2) == options.relative_parity;
    }
    RelativeChannel(const pair_detail::Layout &m, const std::vector<PairType> &types,
                    PairSeriesOptions opt)
        : options(opt) {
        if (opt.relative_axis < 0 || opt.relative_axis >= m.dimension || opt.relative_parity < -1 ||
            opt.relative_parity > 1 || opt.flavor_exchange < -1 || opt.flavor_exchange > 1)
            throw std::invalid_argument("invalid relative axis, parity or flavor exchange");
        for (const auto &a : m.atoms)
            if (a.block != m.atoms.front().block || a.allow_double)
                throw std::invalid_argument(
                    "channel projection requires one hard-core block per cell");
        std::map<PairType, int> lookup;
        for (int i = 0; i < int(types.size()); ++i)
            lookup.emplace(types[i], i);
        std::vector<Eigen::Triplet<Complex>> triplets;
        for (int i = 0; i < int(types.size()); ++i) {
            auto t = types[i];
            if (!keep(t))
                continue;
            if (opt.flavor_exchange && (t.a > t.b || (opt.flavor_exchange < 0 && t.a == t.b)))
                continue;
            int col = int(original.size());
            if (!opt.flavor_exchange || t.a == t.b)
                triplets.emplace_back(i, col, Real(1));
            else {
                std::swap(t.a, t.b);
                Real c = 1 / std::sqrt(Real(2));
                triplets.emplace_back(i, col, c);
                triplets.emplace_back(lookup.at(t), col, c * opt.flavor_exchange);
            }
            original.push_back(i);
        }
        if (original.empty())
            throw std::invalid_argument("empty relative channel");
        basis.resize(types.size(), original.size());
        basis.setFromTriplets(triplets.begin(), triplets.end());
    }
    // For one hard-core block with scalar hopping, h(k)+h(q-k) has
    // harmonic h(d)+h(-d) exp(-2 pi i q.d). Its odd harmonics must vanish
    // before selecting relative parity, including outside either box.
    bool free_tail(const Hops &h, int flavors, Vec3 q) const {
        auto value = [&](int a, Cell d) {
            auto it = h.find({a, a, d});
            return it == h.end() ? Complex{} : it->second;
        };
        bool flat = true;
        for (const auto &[k, x] : h) {
            if (k.a != k.b) {
                if (std::abs(x) > tolerance)
                    throw std::invalid_argument("channel requires flavor-independent free hopping");
                continue;
            }
            Cell d = k.displacement;
            for (int a = 0; a < flavors; ++a)
                if (std::abs(x - value(a, d)) > tolerance * (1 + std::abs(x)))
                    throw std::invalid_argument("channel requires flavor-independent free hopping");
            if (d == Cell{})
                continue;
            Complex z = x + value(k.a, Cell{} - d) * phase(q, -vector_of(d));
            if (std::abs(z) > tolerance * (1 + std::abs(x))) {
                flat = false;
                if (options.relative_parity >= 0 && d[options.relative_axis] % 2)
                    throw std::invalid_argument(
                        "relative parity is not conserved in the free continuum");
            }
        }
        return flat;
    }
    Sparse project(const Sparse &h) const {
        Sparse y = h * basis;
        Sparse block = basis.adjoint() * y;
        Sparse residual = y - basis * block;
        if (residual.norm() > tolerance * (1 + h.norm()))
            throw std::invalid_argument(
                "relative channel is not invariant under the pair interaction");
        return block;
    }
    Sparse exterior(const Sparse &h, const std::map<PairType, int> &outer) const {
        Sparse y = h * basis;
        if (options.relative_parity < 0 && !options.flavor_exchange)
            return y;
        std::vector<PairType> rows(outer.size());
        for (const auto &[t, j] : outer)
            rows[j] = t;
        Real error = 0;
        for (int col = 0; col < y.outerSize(); ++col)
            for (Sparse::InnerIterator it(y, col); it; ++it) {
                auto t = rows[it.row()];
                if (!keep(t))
                    error += std::norm(it.value());
                if (options.flavor_exchange) {
                    std::swap(t.a, t.b);
                    auto partner = outer.find(t);
                    Complex x = partner == outer.end() ? Complex{} : y.coeff(partner->second, col);
                    error += std::norm(it.value() - Real(options.flavor_exchange) * x);
                }
            }
        if (std::sqrt(error) > tolerance * (1 + h.norm()))
            throw std::invalid_argument("relative channel fails the exterior coupling check");
        return y;
    }
};

struct Box {
    Matrix h, sources;
    Sparse exterior;
    int small = 0, boundary = 0;
};
Box relative_box(const pair_detail::Layout &m, const Evaluated &blocks, Vec3 q, PairSpectrum &out,
                 std::size_t limit, std::map<PairType, int> *shared_outer = nullptr) {
    // In a joint frame the single rows precede all relative shells.
    const int offset = blocks.single.empty() ? 0 : int(m.atoms.size());
    if (std::size_t(offset) >= limit)
        throw std::invalid_argument("relative box exceeds max_dimension");
    auto types = domain(m, out.cutoff,
                        std::min(limit, std::size_t(std::numeric_limits<int>::max())) - offset);
    const int n = types.size();
    std::map<PairType, int> index, local_outer;
    auto &outer = shared_outer ? *shared_outer : local_outer;
    std::vector<Eigen::Triplet<Complex>> leakage;
    out.comparison_cutoff = std::max(blocks.support, 2 * out.cutoff / 3);
    Box box;
    box.h = Matrix::Zero(n + offset, n + offset);
    if (out.response) {
        box.sources = Matrix::Zero(n + offset, out.response->total_tensor.cols());
        if (offset)
            box.sources.topRows(offset) = blocks.single_sources;
    }
    for (int i = 0; i < n; ++i) {
        index.emplace(types[i], i + offset);
        if (auto a = blocks.sources.find(types[i]); a != blocks.sources.end())
            box.sources.row(i + offset) = a->second;
        int r = radius(types[i].relative);
        if (r <= out.comparison_cutoff)
            ++box.small;
        if (r < out.cutoff)
            ++box.boundary;
    }
    if (box.small == n || !out.comparison_cutoff) {
        box.small = 0;
        out.comparison_cutoff = 0;
    }
    if (box.small)
        box.small += offset;
    box.boundary += offset;
    auto center = [&](PairType t) -> Vec3 { return pair_center(m, t); };
    for (const auto &[key, v] : blocks.single) {
        Vec3 d =
            vector_of(key.displacement) + m.atoms.at(key.b).position - m.atoms.at(key.a).position;
        box.h(key.a, key.b) += v * phase(q, d);
    }
    for (const auto &[key, v] : blocks.conversion) {
        Vec3 d = vector_of(key.displacement) + m.atoms[key.single].position - center(key.row);
        auto r = index.at(key.row);
        auto g = v * phase(q, d);
        box.h(r, key.single) += g;
        box.h(key.single, r) += std::conj(g);
    }
    for (const auto &[key, v] : blocks.v) {
        Vec3 d = vector_of(key.displacement) + center(key.column) - center(key.row);
        box.h(index.at(key.row), index.at(key.column)) += v * phase(q, d);
    }

    // Input pair anchored at 0. A hopping entry h_ab(delta) moves b to a
    // by -delta. Re-anchor after sorting, including for a crossing hop.
    for (int col = 0; col < n; ++col) {
        auto t = types[col];
        Site pair[2] = {{{}, t.a}, {t.relative, t.b}};
        for (int s = 0; s < 2; ++s)
            for (const auto &[key, h] : blocks.h) {
                if (key.b != pair[s].basis)
                    continue;
                Site x{pair[s].cell - key.displacement, key.a}, y = pair[1 - s];
                if (x.cell == y.cell && !m.allowed(x.basis,y.basis))
                    continue;
                // We visit both constituents of a double. Joining a double
                // contributes sqrt(2) once, leaving one contributes 1/sqrt(2)
                // twice. A diagonal hop contributes once per occupant.
                const bool join = x == y, split = pair[0] == pair[1];
                Real factor = join == split ? Real(1) : join ? std::sqrt(Real(2)) : Real(1) / std::sqrt(Real(2));
                if (y < x)
                    std::swap(x, y);
                PairType row{x.basis, y.basis, y.cell - x.cell};
                Complex value = factor * h * phase(q, center(t) - center(row) - vector_of(x.cell));
                if (radius(row.relative) <= out.cutoff)
                    box.h(index.at(row), col + offset) += value;
                else {
                    auto dest = outer.try_emplace(row, int(outer.size())).first->second;
                    leakage.emplace_back(dest, col + offset, value);
                }
            }
    }
    if (!box.h.allFinite() || (box.h - box.h.adjoint()).norm() > 1e-10L * (1 + box.h.norm()))
        throw std::runtime_error("relative Hamiltonian lost Hermiticity");
    box.exterior.resize(outer.size(), n + offset);
    box.exterior.setFromTriplets(leakage.begin(), leakage.end());
    return box;
}

Real distance(Real e, const std::vector<Interval> &intervals) {
    Real d = std::numeric_limits<Real>::infinity();
    for (auto [lo, hi] : intervals)
        d = std::min(d, std::max({lo - e, e - hi, Real(0)}));
    return d;
}

// Sum projectors inside numerical degeneracies before reporting any intensity.
// The Lorentzian is normalized over the whole real frequency axis.
void project_response(const Matrix &vectors, const Matrix &sources, const PairSpectrumOptions &opt,
                      PairSpectrum &out, Real tol) {
    auto &response = *out.response;
    Matrix a = vectors.adjoint() * sources;
    Matrix sum = Matrix::Zero(a.cols(), a.cols());
    response.structure_factor.assign(opt.frequencies.size(), sum);
    const auto &energies = out.box_energies;
    for (std::size_t first = 0, last; first < energies.size(); first = last) {
        last = first + 1;
        while (last < energies.size() && energies[last] - energies[first] <= tol)
            ++last;
        auto projected = a.middleRows(first, last - first);
        Matrix tensor = projected.adjoint() * projected;
        sum += tensor;
        for (std::size_t w = 0; w < opt.frequencies.size(); ++w) {
            Real x = (opt.frequencies[w] - energies[first]) / opt.eta;
            response.structure_factor[w] += tensor / (pi * opt.eta * (1 + x * x));
        }
        response.groups.push_back({first, last - first, energies[first], std::move(tensor)});
    }
    response.sum_rule_residual = (sum - response.total_tensor).norm();
    if (!sum.allFinite() || !std::isfinite(response.sum_rule_residual) ||
        response.sum_rule_residual > 1e-9L * (1 + sum.norm()))
        throw std::runtime_error("two-particle spectral sum rule failed");
    for (const auto &s : response.structure_factor)
        if (!s.allFinite())
            throw std::runtime_error("nonfinite two-particle structure factor");
}

// The zero-extended finite eigenvector is a trial vector in the infinite
// relative problem. Every hop out of the box contributes to its residual.
void solve(const Box &box, const PairSpectrumOptions &opt, PairSpectrum &out, Real tol) {
    Eigen::SelfAdjointEigenSolver<Matrix> eig(box.h);
    if (eig.info() != Eigen::Success)
        throw std::runtime_error("relative eigensolver failed");
    const int size = box.h.rows();
    out.box_energies.assign(eig.eigenvalues().data(), eig.eigenvalues().data() + size);
    if (out.response)
        project_response(eig.eigenvectors(), box.sources, opt, out, tol);
    std::vector<Real> small;
    if (box.small) {
        Eigen::SelfAdjointEigenSolver<Matrix> fewer(box.h.topLeftCorner(box.small, box.small),
                                                    Eigen::EigenvaluesOnly);
        if (fewer.info() != Eigen::Success)
            throw std::runtime_error("smaller relative eigensolver failed");
        small.assign(fewer.eigenvalues().data(), fewer.eigenvalues().data() + box.small);
    }
    std::vector<bool> used(small.size());
    for (int i = 0; i < size; ++i) {
        Real e = out.box_energies[i];
        Real gap = distance(e, out.continuum);
        if (gap <= tol)
            continue;
        PairLevel c;
        c.energy = e;
        c.box_index = i;
        c.edge_distance = gap;
        bool below = e < out.continuum.front()[0];
        bool above = e > out.continuum.back()[1];
        c.location = below ? "below" : above ? "above" : "gap";
        c.status = "unresolved";
        auto psi = eig.eigenvectors().col(i);
        c.boundary_probability = psi.tail(size - box.boundary).squaredNorm();
        c.residual = (box.h * psi - e * psi).norm();
        c.leakage = (box.exterior * psi).norm();
        // Match outer states by rank from the same edge. For internal gaps,
        // match the nearest unused smaller-box level in the same gap.
        int match = -1;
        if (below)
            match = i;
        else if (above)
            match = box.small - (size - i);
        else {
            Real nearest = gap;
            for (int j = 0; j < box.small; ++j)
                if (!used[j] && std::abs(small[j] - e) < nearest) {
                    nearest = std::abs(small[j] - e);
                    match = j;
                }
        }
        if (match >= 0 && match < box.small && !used[match]) {
            c.cutoff_shift = std::abs(small[match] - e);
            used[match] = true;
        }
        Real margin = distance(e, out.enclosure);
        if (c.cutoff_shift && margin > tol + std::hypot(c.residual, c.leakage) + *c.cutoff_shift)
            c.status = below ? "bound" : above ? "antibound" : "in_gap";
        out.candidates.push_back(std::move(c));
    }
}

template <class Options>
void validate_options(const PairResult &r, Vec3 q, const Options &opt) {
    if (!q.allFinite())
        throw std::invalid_argument("pair momentum must be finite");
    if (opt.cutoff < 1 || opt.cutoff > std::numeric_limits<int>::max() / 4)
        throw std::invalid_argument("pair cutoff must be a positive cell radius");
    if (opt.mesh < 4 || opt.mesh % 2)
        throw std::invalid_argument("pair mesh must be an even integer of at least four");
    if (opt.order < -1 || (opt.order >= 0 && std::size_t(opt.order) > r.pairs.order))
        throw std::invalid_argument("pair truncation exceeds known order");
}
} // namespace

IsolatedPairPoint isolated_pair_series(const Model &model, const IsolatedPairResult &r, Vec3 q) {
    const pair_detail::Layout m(model, r.ground, r.shell);
    const auto &s = r.shell;
    const auto powers = s.order + 1;
    std::map<PairType, int> index;
    for (const auto &[key, c] : s.coefficients) {
        if (!valid_pair_type(m, key.row) || !valid_pair_type(m, key.column) || c.size() != powers)
            throw std::invalid_argument("invalid isolated pair row or order");
        if (key.row == key.column && key.displacement == Cell{} && c[0] != Complex{})
            index.emplace(key.row, index.size());
    }
    if (index.empty())
        throw std::invalid_argument("empty isolated pair basis");
    std::vector<Matrix> h(powers, Matrix::Zero(index.size(), index.size())), sources;
    for (const auto &[key, c] : s.coefficients) {
        Vec3 d = vector_of(key.displacement) + pair_center(m, key.column) - pair_center(m, key.row);
        auto z = phase(q, d);
        for (std::size_t n = 0; n < powers; ++n)
            h[n](index.at(key.row), index.at(key.column)) += z * c[n];
    }
    IsolatedPairPoint out;
    out.q = q;
    auto f = fourier(m, r.ground, s, q, s.order);
    if (!s.transitions.empty()) {
        sources.assign(powers, Matrix::Zero(index.size(), s.transitions.size()));
        for (const auto &[type, a] : f)
            for (std::size_t n = 0; n < powers; ++n)
                sources[n].row(index.at(type)) = a.row(n) / std::sqrt(Real(m.normalization));
        out.total_tensor = convolve(f, s.order, s.transitions.size(), m.normalization);
    }
    out.poles = pair_detail::resolve_poles(std::move(h), sources);
    for (auto &p : out.poles) {
        p.status = r.status;
        p.isolation = r.separation;
    }
    return out;
}

std::vector<Matrix> pair_weight_series(const Model &model, const PairResult &r, Vec3 q,
                                       bool extend_known_order) {
    const pair_detail::Layout m(model, r);
    if (r.pairs.coupled)
        throw std::invalid_argument("use the coherent coupled spectrum for weights");
    if (r.pairs.transitions.empty())
        throw std::invalid_argument("pair weights require probes");
    const int n = r.pairs.order;
    auto f = fourier(m, r.ground, r.pairs, q, n);
    int extra = 0;
    if (extend_known_order) {
        // An unknown coefficient A_(n+1) can enter A^dagger A no
        // earlier than n+1+d. Test exact zeros before summing phases.
        // Use the smallest d across all probes for a common tensor.
        extra = n + 1;
        for (const auto &probe : r.pairs.transitions)
            for (const auto &[key, coefficients] : probe)
                for (int k = 0; k < extra; ++k)
                    if (coefficients[k] != Complex{}) {
                        extra = k;
                        break;
                    }
    }
    return convolve(f, n + extra, r.pairs.transitions.size(), m.normalization);
}

PairSpectrum pair_spectrum(const Model &model, const PairResult &r, Vec3 q, Real lambda,
                           PairSpectrumOptions opt) {
    const pair_detail::Layout m(model,r);
    validate_options(r, q, opt);
    if (!std::isfinite(lambda))
        throw std::invalid_argument("pair coupling must be finite");
    if (opt.frequencies.empty() && opt.eta != 0)
        throw std::invalid_argument("supply a frequency grid with eta");
    if (!opt.frequencies.empty()) {
        if (r.pairs.transitions.empty())
            throw std::invalid_argument("pair response requires probes");
        if (!std::isfinite(opt.eta) || opt.eta <= 0)
            throw std::invalid_argument("pair response requires finite positive eta");
        for (Real w : opt.frequencies)
            if (!std::isfinite(w))
                throw std::invalid_argument("pair frequencies must be finite");
    }
    PairSpectrum out;
    out.cutoff = opt.cutoff;
    out.mesh = opt.mesh;
    out.order = opt.order < 0 ? int(r.pairs.order) : opt.order;
    auto blocks = evaluate_blocks(m, r, out.order, lambda);
    if (!r.pairs.transitions.empty()) {
        auto &response = out.response.emplace();
        const int count = r.pairs.transitions.size();
        auto f = fourier(m, r.ground, r.pairs, q, out.order);
        response.total_tensor_series = convolve(f, out.order, count, m.normalization);
        response.total_tensor = Matrix::Zero(count, count);
        for (const auto &[type, a] : f) {
            Matrix row = a.row(out.order);
            for (int n = out.order; n-- > 0;)
                row = lambda * row + a.row(n);
            row /= std::sqrt(Real(m.normalization));
            if (!row.allFinite())
                throw std::invalid_argument("nonfinite evaluated pair amplitude");
            if (row.cwiseAbs().maxCoeff() != 0) {
                response.total_tensor.noalias() += row.adjoint() * row;
                blocks.sources.emplace(type, std::move(row));
                blocks.support = std::max(blocks.support, radius(type.relative));
            }
        }
    }
    if (r.pairs.coupled && out.response) {
        // Stack amplitudes before diagonalization. In particular, the
        // single-pair cross terms retain bond centres and complex phases.
        const int count = r.ground.transitions.size();
        const int b = m.atoms.size();
        auto &response = *out.response;
        std::vector<Matrix> f(out.order + 1, Matrix::Zero(b, count));
        for (int j = 0; j < count; ++j) {
            const auto &probe = r.ground.transitions[j];
            for (const auto &[key, c] : probe.amplitudes) {
                validate_cell(key.displacement, m.dimension);
                if (key.a < 0 || key.a >= b || key.b < 0 || key.b >= int(probe.positions.size()) ||
                    c.size() != r.pairs.order + 1)
                    throw std::invalid_argument("invalid coupled single amplitude");
                Vec3 d = vector_of(key.displacement) + probe.positions.at(key.b) -
                         m.atoms.at(key.a).position;
                auto phase_factor = phase(q, d) / std::sqrt(Real(m.normalization));
                for (int n = 0; n <= out.order; ++n)
                    f[n](key.a, j) += phase_factor * c.at(n);
            }
        }
        auto &s = blocks.single_sources;
        s = f.back();
        for (int n = out.order; n-- > 0;)
            s = lambda * s + f[n];
        if (!s.allFinite())
            throw std::invalid_argument("nonfinite coupled amplitude");
        response.total_tensor.noalias() += s.adjoint() * s;
        for (int n = 0; n <= out.order; ++n)
            for (int k = 0; k <= n; ++k)
                response.total_tensor_series[n].noalias() += f[k].adjoint() * f[n - k];
    }
    if (blocks.support > opt.cutoff)
        throw std::invalid_argument(
            "pair cutoff excludes interaction or probe support, need at least " +
            std::to_string(blocks.support) + " cells");
    auto box = relative_box(m, blocks, q, out, opt.max_dimension);
    const Real tol = 1e-11L * (1 + box.h.cwiseAbs().rowwise().sum().maxCoeff());
    continuum(m, blocks.h, q, out, tol);
    solve(box, opt, out, tol);
    return out;
}

namespace {
pair_detail::Operators series_box(const pair_detail::Layout &m, Vec3 q, const PairSeriesOptions &opt,
                                  std::vector<Evaluated> &coeff, const Amplitudes &sources, int probes,
                                  PairSeries &out) {
    pair_detail::Operators op;
    auto types = domain(m, out.cutoff, opt.max_dimension);
    const int d = types.size(), b = m.atoms.size();
    auto &zero = coeff[0];
    op.interacting_reference = !zero.v.empty();
    for (const auto &[key, value] : zero.v)
        if (key.row != key.column || key.displacement != Cell{})
            throw std::invalid_argument("pair series needs a diagonal bare interaction");
    for (auto &[key, t] : zero.h)
        if (key.a != key.b || key.displacement != Cell{})
            throw std::invalid_argument("pair series needs diagonal bare hopping");
    std::vector<Real> gaps;
    for (int i = 0; i < b; ++i) {
        Real gap = checked_real(zero.h[{i, i, {}}], "bare gap");
        if (!(gap > 0))
            throw std::invalid_argument("pair series needs positive bare gaps");
        for (auto previous : gaps)
            if (same_energy(previous, gap)) {
                gap = previous;
                break;
            }
        gaps.push_back(gap);
    }
    std::vector<Real> sums;
    for (auto t : types) {
        Real e = gaps[t.a] + gaps[t.b];
        auto it = std::find_if(sums.begin(), sums.end(), [&](Real x) { return same_energy(e, x); });
        if (it == sums.end())
            sums.push_back(e);
        else
            e = *it;
        op.diagonal.push_back(e);
    }
    std::sort(sums.begin(), sums.end());
    if (op.interacting_reference) {
        // A shifted near pair can coincide with a different free channel.
        // Use one parent space with zero additive offset. Split it with
        // the full H0 and compare to *all* asymptotically free channels.
        sums = {0};
        op.diagonal.assign(d, 0);
        gaps.clear();
    }
    std::optional<RelativeChannel> channel;
    if(opt.relative_parity!=-1 || opt.flavor_exchange || opt.relative_axis) {
        if(sums.size()!=1 || (opt.relative_parity==-1 && opt.relative_axis))
            throw std::invalid_argument("relative channels need one bare pair shell and a parity selection for a nonzero axis");
        channel.emplace(m,types,opt);
        for(const auto &block:coeff)channel->free_tail(block.h,b,q);
    }
    // Skip global scalar shifts before the first splitting. For unequal
    // gaps the off-shell first-order couplings must be retained.
    int s = op.interacting_reference ? 0 : 1;
    while (s > 0 && s <= out.order && sums.size() == 1) {
        auto &x = coeff[s];
        Real shift = checked_real(x.h[{0, 0, {}}], "onsite shift");
        bool scalar = x.v.empty();
        for (int i = 0; i < b; ++i)
            scalar &= x.h[{i, i, {}}] == Complex(shift);
        for (const auto &[key, t] : x.h)
            scalar &= key.a == key.b && key.displacement == Cell{};
        if (!scalar)
            break;
        op.scalar.push_back(2 * shift);
        ++s;
    }
    if (probes) {
        op.sources.assign(out.order + 1, Matrix::Zero(d, probes));
        for (int i = 0; i < d; ++i)
            if (auto it = sources.find(types[i]); it != sources.end())
                for (int n = 0; n <= out.order; ++n)
                    op.sources[n].row(i) = it->second.row(n) / std::sqrt(Real(m.normalization));
    }
    if (s > out.order)
        return op; // no splitting to this order
    out.splitting_order = s;
    PairSpectrum tmp;
    tmp.cutoff = out.cutoff;
    tmp.mesh = out.mesh;
    std::map<PairType, int> outer;
    for (int n = s; n <= out.order; ++n) {
        auto box = relative_box(m, coeff[n], q, tmp, opt.max_dimension, &outer);
        op.h.emplace_back(box.h.sparseView());
        op.exterior.push_back(std::move(box.exterior));
        op.small = box.small;
    }
    for (auto &x : op.exterior)
        x.conservativeResize(outer.size(), d);
    if(channel) {
        const auto &P=*channel;
        op.small=int(std::lower_bound(P.original.begin(),P.original.end(),op.small)-P.original.begin());
        // A parity projection can remove every site in the outer shell.
        // Comparing a projected space to itself cannot certify a pole.
        if (op.small == int(P.original.size()))
            op.small = 0;
        op.diagonal.assign(P.original.size(),sums.front());
        for(auto &source:op.sources)source=(P.basis.adjoint()*source).eval();
        for(auto &h:op.h)h=P.project(h);
        for(auto &x:op.exterior)x=P.exterior(x,outer);
        // Only a verified flat free continuum and a scalar restriction
        // permit moving the splitting to a later perturbation order.
        while (s > 0 && !op.h.empty() && P.free_tail(coeff[s].h, b, q)) {
            auto &h = op.h.front();
            Real center = 2 * checked_real(coeff[s].h[{0, 0, {}}], "flat pair shift");
            Sparse identity(h.rows(), h.cols());
            identity.setIdentity();
            Sparse residual = h - center * identity;
            if (residual.norm() + op.exterior.front().norm() > P.tolerance * (1 + h.norm()))
                break;
            op.scalar.push_back(center);
            op.h.erase(op.h.begin());
            op.exterior.erase(op.exterior.begin());
            ++s;
        }
        if (op.h.empty()) {
            out.splitting_order = 0;
            return op;
        }
        out.splitting_order = s;
    }
    out.comparison_cutoff = op.small ? tmp.comparison_cutoff : 0;
    // The continuum at fixed momentum is independent of the relative box.
    if (!out.shells.empty())
        return op;
    for (Real e : sums) {
        PairShell shell;
        shell.bare_energy = e;
        continuum(m, coeff[s].h, q, tmp, 1e-12L, gaps, e);
        shell.continuum = std::move(tmp.continuum);
        shell.enclosure = std::move(tmp.enclosure);
        out.shells.push_back(std::move(shell));
    }
    return op;
}
} // namespace

PairSeries pair_bound_series(const Model &model, const PairResult &r, Vec3 q, PairSeriesOptions opt) {
    const pair_detail::Layout m(model, r);
    if (r.pairs.coupled)
        throw std::invalid_argument("pair-only pole series cannot use coupled kernels");
    PairSeries out;
    out.order = opt.order < 0 ? int(r.pairs.order) : opt.order;
    const bool automatic_start = opt.cutoff == -1;
    if (automatic_start && !opt.fixed_cutoff)
        opt.cutoff = 1;
    validate_options(r, q, opt);
    if (!std::isfinite(opt.tolerance) || opt.tolerance <= 0 || opt.tolerance >= 1)
        throw std::invalid_argument("pair series tolerance must be between zero and one");
    if (!out.order)
        throw std::invalid_argument("pair series requires a positive expansion order");
    out.mesh = opt.mesh;
    out.tolerance = opt.tolerance;

    // Evaluate all known powers once. A cancellation at a particular lambda
    // cannot remove a required row from a formal series.
    std::vector<Evaluated> coeff;
    int support = 0;
    for (int n = 0; n <= out.order; ++n) {
        coeff.push_back(evaluate_blocks(m, r, n, 0, true));
        support = std::max(support, coeff.back().support);
    }
    const int probes = r.pairs.transitions.size();
    Amplitudes sources;
    if (probes)
        sources = fourier(m, r.ground, r.pairs, q, out.order);
    for (const auto &[t, a] : sources)
        if (!a.isZero(0))
            support = std::max(support, radius(t.relative));
    for (auto &block : coeff)
        block.support = support;
    if (opt.fixed_cutoff && opt.cutoff < support)
        throw std::invalid_argument(
            "pair cutoff excludes interaction or probe support, need at least " +
            std::to_string(support) + " cells");
    const int limit = largest_cutoff(m, opt.max_dimension);
    if (std::max(opt.cutoff, support) > limit)
        throw std::invalid_argument("required relative box exceeds max_dimension");
    // A shallow bound level can still lie inside the continuum in a very
    // small box. Give the candidate search at least 32 nonzero relative
    // translations modulo reversal, subject to a modest initial matrix size.
    const int search = std::min(m.dimension == 1 ? 32 : m.dimension == 2 ? 4 : 2,
                                largest_cutoff(m, std::min<std::size_t>(256, opt.max_dimension)));
    out.cutoff = opt.cutoff;
    if (!opt.fixed_cutoff) {
        // Leave space for a smaller comparison box with full source support.
        const int start = std::max({2, support + 1, automatic_start ? std::max(out.order, search)
                                                                   : opt.cutoff});
        out.cutoff = std::min(start, limit);
    }
    for (;;) {
        out.cutoff_history.push_back(out.cutoff);
        auto op = series_box(m, q, opt, coeff, sources, probes, out);
        const bool retry = pair_detail::solve_series(op, out);
        const bool search_more = out.cutoff < search &&
            std::any_of(out.shells.begin(), out.shells.end(), [](const PairShell &shell) {
                return shell.poles.empty() && shell.rejected.empty();
            });
        if (opt.fixed_cutoff || (!retry && !search_more))
            return out;
        if (out.cutoff == limit) {
            out.cutoff_limited = true;
            return out;
        }
        // Grow by roughly half the current volume. Always try the last
        // admissible radius before reporting a dimension-limited result.
        out.cutoff = search_more ? search :
            std::min(limit, out.cutoff + std::max(1, out.cutoff / (2 * m.dimension)));
        for (auto &shell : out.shells) {
            shell.poles.clear();
            shell.rejected.clear();
        }
    }
}
} // namespace glc
