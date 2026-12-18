#include "renyi.hpp"
#include "compensated_sum.hpp"
#include "ground_clusters.hpp"
#include "renyi_cuts.hpp"
#include "site_order.hpp"

namespace glc::experimental {
namespace {
using Polynomial = std::vector<Matrix>;
using local_detail::Space;

Polynomial multiply(const Polynomial &a, const Polynomial &b) {
    Polynomial c(a.size(), Matrix::Zero(a[0].rows(), b[0].cols()));
    for (std::size_t n = 0; n < c.size(); ++n)
        for (std::size_t k = 0; k <= n; ++k)
            c[n].noalias() += a[k] * b[n - k];
    return c;
}

// Trace the last product without materializing another matrix series.
Series log_trace(const Polynomial &a, const Polynomial &b) {
    Series tr(a.size() - 1);
    for (std::size_t n = 0; n < a.size(); ++n) {
        Real sum = 0, err = 0;
        for (std::size_t k = 0; k <= n; ++k) {
            // Both factors are Hermitian coefficient by coefficient.
            const auto &u = a[k], &v = b[n - k];
            for (int i = 0; i < u.size(); ++i)
                detail::add_compensated(sum, err, (std::conj(u.data()[i]) * v.data()[i]).real());
        }
        tr.c[n] = sum + err;
    }
    return logarithm(tr);
}

Series renyi(const Polynomial &rho, int index) {
    if (index == 2)
        return -Real(1) * log_trace(rho, rho);
    // Binary powering in the truncated series ring. The cost depends
    // logarithmically on the index, with no tensor product of replicas.
    auto power = rho;
    unsigned m = unsigned(index - 1);
    for (unsigned bit = std::bit_floor(m) >> 1; bit; bit >>= 1) {
        power = multiply(power, power);
        if (bit & m)
            power = multiply(power, rho);
    }
    return (Real(1) / (1 - index)) * log_trace(power, rho);
}

Polynomial density(const Space &s, const std::vector<Vector> &psi, Mask mask) {
    int da = 1, db = 1;
    for (int i = 0; i < int(s.dims.size()); ++i)
        ((mask >> i) & 1 ? da : db) *= s.dims[i];
    // The complete product fits the checked Space index. Always trace
    // out the larger subsystem of the pure state.
    if (da > db) {
        mask = ~mask;
        std::swap(da, db);
    }
    Polynomial m(psi.size(), Matrix(da, db));
    for (int r = 0; r < int(s.size()); ++r) {
        int a = 0, b = 0;
        for (int i = 0; i < int(s.dims.size()); ++i) {
            int &x = (mask >> i) & 1 ? a : b;
            int level = s.ranked() ? s.digit(s.ranks[r], i) : (*s.tuples[r])[i];
            x = x * s.dims[i] + level;
        }
        for (std::size_t j = 0; j < m.size(); ++j)
            m[j](a, b) = psi[j][r];
    }
    Polynomial rho(m.size(), Matrix::Zero(da, da));
    for (std::size_t n = 0; n < m.size(); ++n)
        for (std::size_t k = 0; k <= n; ++k)
            rho[n].noalias() += m[k] * m[n - k].adjoint();
    return rho;
}

struct Weight {
    std::vector<Series> value;
    std::size_t masks = 0, states = 0;
};

struct RenyiDriver : GroundClusters {
    const RenyiRequest &request;
    CutGeometry cuts;
    SiteOrder bound;
    bool parity = false;
    RenyiResult result;
    std::vector<Series> error;

    RenyiDriver(const CompiledModel &model, const Prepared *p, const Model &geometry, int order,
                const RenyiRequest &req, Limits opts)
        : GroundClusters(model, p, geometry, order, std::move(opts)), request(req),
          cuts(geometry, req.planes), error(req.indices.size(), Series(order)) {
        if (req.indices.empty() ||
            std::any_of(req.indices.begin(), req.indices.end(), [](int k) { return k < 2; }))
            throw std::invalid_argument("Renyi indices must be integers >= 2");
        // Closing a replica trace can join different configurations across
        // the cut. The return-path support for a single vacuum is insufficient.
        limits.compact_states = false;
        if (limits.site_clusters)
            bound = site_order(*spin, limits, n, 0, false);
        // In a replica trace each two-level site flips evenly across all
        // copies. Scalar normalization factors also close. Existing XOR
        // filters thus apply to the unmarked high-field interaction graph.
        // Ising keeps its full reference screens; local terms can be factored.
        parity = limits.selection_rules && spin && !spin->ising && !limits.site_clusters &&
                 graph.terms.size() == spin->terms.size() &&
                 std::all_of(geometry.atoms.begin(), geometry.atoms.end(),
                             [](const Atom &a) { return a.twice_spin == 1; });
        result.values = error;
    }

    Weight solve(const Cluster &c) const {
        auto sites = cluster_sites(graph, c);
        auto masks = cuts.weights(sites);
        Weight w;
        w.value.assign(request.indices.size(), Series(n));
        // Retain the stability check even on a cluster without a crossing.
        if ((masks.empty() && !(spin && spin->ising)) ||
            (parity && !can_contribute(*spin, c, n, false)))
            return w;
        finite(c, sites, n, {}, [&](const Space &s, const auto &h) {
            if (masks.empty())
                return;
            // At most one bipartition is materialized per worker. d_A^2
            // never exceeds the complete number of product states.
            long double bytes = (n + 1.L) * (sizeof(Complex) * s.size() + sizeof(Matrix)) * 6 +
                                (n + 1.L) * sizeof(Real) * (request.indices.size() + 4);
            if (bytes > limits.max_dense_workspace_bytes)
                throw std::length_error("Renyi contraction exceeds max_local_workspace_bytes");
            local_detail::Workspace::Lease lease(workspace, std::size_t(bytes));
            auto psi = finite_vacuum_state(s.energies, s.embed(h), n);
            w.states = s.size();
            w.masks = masks.size();
            for (const auto &[mask, factor] : masks) {
                auto rho = density(s, psi, mask);
                for (std::size_t j = 0; j < request.indices.size(); ++j)
                    w.value[j] = w.value[j] + factor * renyi(rho, request.indices[j]);
            }
        });
        return w;
    }

    RenyiResult run(Progress progress) {
        auto opts = limits;
        opts.selection_rules = parity;
        auto clusters =
            enumerate_clusters(parity ? *spin : graph, limits.site_clusters ? bound.limit : n, opts,
                               progress, true, false);
        result.clusters = clusters.size();
        std::map<Cluster, std::vector<Series>> previous;
        auto reduce = [&](const Cluster &c, Weight &w, int workers) {
            result.workers = std::max(result.workers, workers);
            if (!w.masks)
                return; // A child cannot cross a plane missed by its parent.
            result.solves++;
            result.states = std::max(result.states, w.states);
            result.masks += w.masks;
            // Shifting a child only reindexes the complete sum of interface
            // placements. Each occurrence of that child contributes once.
            children(c, [&](Cluster sub) {
                auto it = previous.find(canonicalize(graph, std::move(sub)).terms);
                if (it != previous.end())
                    for (std::size_t j = 0; j < w.value.size(); ++j)
                        w.value[j] = w.value[j] - it->second[j];
            });
            for (std::size_t j = 0; j < w.value.size(); ++j) {
                for (int k = 0; k <= n; ++k) {
                    auto &x = w.value[j].c[k];
                    if (!std::isfinite(x))
                        throw std::overflow_error("nonfinite Renyi entropy");
                    // Across all replicas each active site must change at
                    // least twice. In a term expansion each term must occur.
                    if (k < 2 ||
                        (limits.site_clusters ? bound.sites(k) : std::size_t(k)) < c.size()) {
                        result.residual = std::max(result.residual, std::abs(x));
                        x = 0;
                    } else
                        detail::add_compensated(result.values[j].c[k], error[j].c[k], x);
                }
            }
            if (c.size() < clusters.back().size())
                previous.emplace(c, std::move(w.value));
        };
        batches<Weight>(clusters, [&](const Cluster &c) { return solve(c); }, reduce);
        for (std::size_t j = 0; j < error.size(); ++j)
            result.values[j] = result.values[j] + error[j];
        result.workspace = workspace.peak();
        return std::move(result);
    }
};
} // namespace

RenyiResult renyi_entropy(const Model &m, const Reference &ref, int n, const RenyiRequest &req,
                          Limits opts, Progress progress) {
    auto p = prepare_zero_temperature(m, {}, ref);
    if (opts.site_clusters)
        center_site_perturbation(p);
    auto cm = spin_product(p);
    return RenyiDriver(cm, &p, m, n, req, opts).run(std::move(progress));
}

RenyiResult renyi_entropy(const CompiledModel &m, int n, const RenyiRequest &req, Limits opts,
                          Progress progress) {
    auto geometry = m.geometry();
    // A local change of basis is harmless only when every constituent
    // belongs to the same subsystem on every translated copy.
    for (std::size_t a = 0; a < m.model.sites.size(); ++a) {
        const auto &site = m.model.sites[a];
        if (site.spins.empty())
            continue;
        auto &pos = geometry.atoms[a].position;
        pos += site.spins.front().position;
        for (const auto &plane : req.planes) {
            auto layer = [&](const Vec3 &r) {
                Real x = plane.offset;
                for (int k = 0; k < geometry.dimension; ++k)
                    x -= plane.normal[k] * r[k];
                return std::ceil(x);
            };
            for (const auto &member : site.spins)
                if (layer(site.position + member.position) != layer(pos))
                    throw std::invalid_argument("translated Renyi cut splits a local block");
        }
    }
    return RenyiDriver(m, nullptr, geometry, n, req, opts).run(std::move(progress));
}
} // namespace glc::experimental
