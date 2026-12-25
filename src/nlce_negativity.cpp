#include "nlce_negativity.hpp"
#include "nlce_sectors.hpp"
#include <set>

namespace glc::experimental::nlce_detail {
namespace {
using Mask = std::uint64_t;
using Groups = std::vector<std::vector<int>>;

// A site permutation verified on the complete coloured Hamiltonian maps
// equivalent cuts to each other. It need not fix the physical cut. Retain
// the signed multiplicity of each placement for the linked subtraction.
std::set<Mask> reduce_cuts(const Space &s, Job &job, const NLCERequest &r) {
    std::set<Mask> masks;
    const Mask all = (Mask(1) << s.stride.size()) - 1;
    auto generators =
        r.automorphisms ? site_involutions(s, Perm(s.stride.size())) : std::vector<Perm>{};
    for (auto &m : job.measurements) {
        decltype(m.cuts) cuts;
        for (auto [mask, factor] : m.cuts) {
            if (!factor || std::none_of(s.h.terms.begin(), s.h.terms.end(), [&](auto &v) {
                    return v.j >= 0 && (((mask >> v.i) ^ (mask >> v.j)) & 1);
                }))
                continue;
            std::vector<Mask> orbit{mask};
            // The generators are commuting involutions.
            for (auto &p : generators)
                for (Size k = 0, count = orbit.size(); k < count; ++k) {
                    Mask image = 0;
                    for (Size i = 0; i < p.size(); ++i)
                        image |= ((orbit[k] >> i) & 1) << p[i];
                    orbit.push_back(std::min(image, all ^ image));
                }
            cuts[*std::min_element(orbit.begin(), orbit.end())] += factor;
        }
        std::erase_if(cuts, [](auto &kv) { return !kv.second; });
        for (auto [mask, factor] : cuts)
            masks.insert(mask);
        m.cuts.swap(cuts);
    }
    return masks;
}

// left[x] is the contribution of A to the mixed-radix product index.
// Transposition swaps only those digits. It does not conjugate the entry.
struct Transpose {
    std::vector<int> left;
    Groups blocks;
    // Global reversal of every local basis is a real product permutation.
    // If it commutes with H it also commutes with every partial transpose.
    // A block mapped to itself is still needed in full.
    int copies(const std::vector<int> &g) const {
        const int other = int(left.size()) - 1 - g.back();
        return (g.front() < other) ? 2 : (g.front() == other ? 1 : 0);
    }
    Transpose(const Space &s, Mask mask, const Groups &components) : left(s.d) {
        for (Size i = 0; i < s.stride.size(); ++i)
            if ((mask >> i) & 1)
                for (int x = 0; x < s.d; ++x)
                    left[x] += x / s.stride[i] % s.h.dims[i] * s.stride[i];
        if (components.size() == 1) {
            blocks = components;
            return;
        }
        // exp(-beta H) can fill every component of H, including entries
        // absent in H. Union the transposed support of each complete block.
        // No numerical zero test or assumption about a charge is needed.
        std::vector<int> parent(s.d), rank(s.d);
        std::iota(parent.begin(), parent.end(), 0);
        auto root = [&](int x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (auto &g : components)
            for (Size i = 0; i < g.size(); ++i)
                for (Size j = 0; j < i; ++j) {
                    int x = g[i], y = g[j], shift = left[y] - left[x];
                    int a = root(x + shift), b = root(y - shift);
                    if (a == b)
                        continue;
                    if (rank[a] < rank[b])
                        std::swap(a, b);
                    parent[b] = a;
                    rank[a] += rank[a] == rank[b];
                }
        std::fill(rank.begin(), rank.end(), -1);
        for (int x = 0; x < s.d; ++x) {
            int &id = rank[root(x)];
            if (id < 0) {
                id = int(blocks.size());
                blocks.emplace_back();
            }
            blocks[id].push_back(x);
        }
    }
};
} // namespace

Size estimate_negativity(Job &job, const NLCERequest &r, Size fixed) {
    const Size d = job.h.size;
    bool real = r.limits.thermal_real_arithmetic;
    for (auto &term : job.h.terms)
        real &= term.op->real;
    const Size scalar = (r.double_precision ? sizeof(double) : sizeof(Real)) * (real ? 1 : 2);
    Size bytes = plus(fixed, product(d, plus(1024, product(r.points(), sizeof(Real)))));
    bytes = plus(bytes, product(r.points(), 512));
    for (auto &m : job.measurements)
        bytes = plus(bytes, product(m.cuts.size(), 384));
    if (job.h.diagonal && r.limits.sector_blocks)
        return bytes;
    // Never construct components or inspect a quadratic support on an
    // already oversized request. A plan may exceed the solve budget.
    auto conservative = [&] {
        return plus(bytes, product(product(d, d), 7 * scalar + sizeof(Complex)));
    };
    const auto budget = r.limits.max_dense_workspace_bytes;
    if (d > Size(std::numeric_limits<int>::max()) || bytes > budget ||
        (r.limits.max_states && d > *r.limits.max_states))
        return conservative();
    Space s(job.h);
    auto groups = s.components(r.limits.sector_blocks);
    Size largest = 0, entries = 0;
    for (auto &g : groups) {
        largest = std::max(largest, g.size());
        entries = plus(entries, product(g.size(), g.size()));
    }
    auto &stats = job.state_stats;
    const auto masks = reduce_cuts(s, job, r);
    const Size square = product(largest, largest);
    if (masks.empty() || job.h.diagonal ||
        std::all_of(r.betas.begin(), r.betas.end(), [](Real b) { return !b; }))
        return plus(bytes, product(square, 5 * scalar));
    stats.distinct_cuts = masks.size();
    stats.density_entries = entries;
    job.stream_block = largest;
    // Retain component eigenvectors and one Gibbs matrix per component.
    // ED lifts one component in extended complex coordinates. At measurement
    // time we instead need one weighted-vector product or one transpose solve.
    bytes = plus(bytes, product(entries, 2 * scalar));
    if (bytes > budget)
        return conservative();
    bytes = plus(bytes, product(masks.size(), product(d, 80)));
    if (bytes > budget)
        return conservative();
    for (Mask mask : masks) {
        const Transpose cut(s, mask, groups);
        for (auto &block : cut.blocks)
            stats.transpose_block = std::max(stats.transpose_block, block.size());
    }
    const Size ed = product(square, sizeof(Complex) + 5 * scalar);
    const Size transposed =
        product(product(stats.transpose_block, stats.transpose_block), 5 * scalar);
    return plus(bytes, std::max(ed, transposed));
}

template <class Scalar>
void Negativity<Scalar>::capture(const Matrix &basis, int first, const std::vector<int> &states) {
    auto &c = components.emplace_back();
    c.first = first;
    c.states = states;
    if constexpr (std::is_floating_point_v<Scalar>)
        c.vectors = basis.real().template cast<Scalar>();
    else
        c.vectors = basis.template cast<Scalar>();
}

template <class Scalar>
void Negativity<Scalar>::measure(const Space &s, Job &job, const std::vector<Ensemble> &thermal,
                                 bool pair, const std::function<Energies(Dense &)> &levels) {
    using Number = typename Dense::RealScalar;

    for (auto &m : job.measurements)
        m.raw[{Quantity::log_negativity}].resize(thermal.size());
    if (components.empty())
        return;
    Groups groups;
    std::vector<int> id(s.d, -1), index(s.d);
    for (auto &c : components) {
        for (int k = 0; k < int(c.states.size()); ++k) {
            const int x = c.states[k];
            id[x] = int(groups.size());
            index[x] = k;
        }
        groups.push_back(std::move(c.states));
    }
    check(std::find(id.begin(), id.end(), -1) == id.end(), "incomplete Gibbs basis");
    std::map<Mask, Transpose> cuts;
    for (auto &m : job.measurements)
        for (auto [mask, factor] : m.cuts)
            cuts.try_emplace(mask, s, mask, groups);
    for (Size t = 0; t < thermal.size(); ++t) {
        auto &grid = thermal[t];
        if (!grid.beta)
            continue;
        for (auto &c : components) {
            auto p = grid.weights.segment(c.first, c.vectors.cols()).template cast<Number>();
            Dense weighted = c.vectors * p.asDiagonal();
            c.density.noalias() = weighted * c.vectors.adjoint();
        }
        std::map<Mask, Real> values;
        for (auto &[mask, cut] : cuts) {
            Real mass = 0, error = 0, trace = 0, correction = 0;
            Real small = 0;
            for (auto &g : cut.blocks) {
                int copies = pair ? cut.copies(g) : 1;
                if (!copies)
                    continue;
                check(g.size() <= job.state_stats.transpose_block, "transpose block exceeds plan");
                Dense block(g.size(), g.size());
                for (Size j = 0; j < g.size(); ++j)
                    for (Size i = j; i < g.size(); ++i) {
                        int x = g[i], y = g[j], shift = cut.left[y] - cut.left[x];
                        int a = x + shift, b = y - shift;
                        block(i, j) = id[a] == id[b] ? components[id[a]].density(index[a], index[b])
                                                     : Scalar(0);
                    }
                // Both Hermitian solvers consume only the lower triangle.
                auto eigenvalues = levels(block);
                const Real scale = 16 * std::numeric_limits<Number>::epsilon() * g.size() *
                                   eigenvalues.cwiseAbs().maxCoeff();
                for (Real v : eigenvalues) {
                    detail::add_compensated(trace, correction, copies * v);
                    if (v < 0) {
                        detail::add_compensated(mass, error, -copies * v);
                        if (-v <= scale)
                            small -= copies * v;
                    }
                }
            }
            auto &stats = job.state_stats;
            stats.max_small_negative_mass = std::max(stats.max_small_negative_mass, small);
            stats.max_trace_error =
                std::max(stats.max_trace_error, std::abs((trace + correction) - 1));
            check(stats.max_trace_error <= 256 * std::numeric_limits<Number>::epsilon() * s.d,
                  "partial transpose lost thermal normalization");
            // Preserve weak negative eigenvalues. A fixed absolute cutoff
            // would bias the onset. Take the log only after all blocks.
            values[mask] = std::log1p(2 * (mass + error));
        }
        for (Size i = 0; i < job.measurements.size(); ++i) {
            auto &m = job.measurements[i];
            auto &value = m.raw[{Quantity::log_negativity}][t];
            Complex err{};
            for (auto [mask, factor] : m.cuts)
                detail::add_compensated(value, err, factor * values.at(mask));
            value += err;
        }
    }
}

template struct Negativity<double>;
template struct Negativity<std::complex<double>>;
template struct Negativity<Real>;
template struct Negativity<Complex>;
} // namespace glc::experimental::nlce_detail
