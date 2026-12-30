#include "classical_graphs.hpp"
#include "classical_dressing.hpp"

namespace glc::classical {
json spatial(const json &, const Settings &, Progress, bool inspect);
void kubo(json &, const json &, const Settings &, Progress);
template <class T>
void output(json &out, const Row<T> &sum, const PreparedSpins<T> &m, const SeriesRing<T> &r,
            const Settings &cfg) {
    const int p = r.order, sites = int(m.sites.size());
    auto put = [&](std::string name, Row<T> values, bool offset = false) {
        for (bool per_site : {false, true}) {
            auto v = values;
            if (per_site)
                for (auto &x : v)
                    x /= sites;
            auto &s = out["series"][name + (per_site ? "_per_site" : "_per_cell")];
            s = {{"variable", "beta"},
                 {"normalization",
                  per_site ? "per spin site, averaged over the basis" : "per translation cell"},
                 {"known_order", v.size() - 1}};
            if (offset) {
                if constexpr (std::is_same_v<T, Real>)
                    v[0] += Real(m.signs) * std::log(Real(2)) / (per_site ? sites : 1);
#ifdef GLC_WITH_EXACT
                else {
                    mpz_class dim = mpz_class(1) << m.signs;
                    T f = 1;
                    if (per_site)
                        f /= sites;
                    s["log_offset"] = {{"argument", dim.get_str()}, {"multiplier", encode(f)}};
                }
#endif
            }
            s["coefficients"] = encode(v);
        }
    };
    auto column = [&](int j) {
        Row<T> v(p + 1);
        for (int i = 0; i <= p; ++i)
            v[i] = sum[i * r.width + j];
        return v;
    };
    auto log = column(0);
    put("log_partition", log, true);
    Row<T> energy(p), heat(p + 1), entropy(p + 1);
    for (int i = 1; i <= p; ++i) {
        energy[i - 1] = -i * log[i];
        heat[i] = i * (i - 1) * log[i];
        entropy[i] = (1 - i) * log[i];
    }
    put("energy", energy);
    put("heat_capacity_over_kB", heat);
    put("entropy_over_kB", entropy, true);
    if (!r.count)
        return;
    out["source_convention"] = "H(t)=H-sum_i t_i Q_i";
    if (r.degree > 2) {
        out["field_order"] = r.degree;
        out["field_derivative_convention"] = "d^k log Z(H-tQ)/dt^k at t=0, including k!";
        T factorial = 1;
        for (int k = 1; k <= r.degree; ++k) {
            auto v = column(k);
            factorial *= k;
            for (auto &x : v)
                x *= factorial;
            put("field_derivative_" + std::to_string(k), v);
        }
    }
    bool multi = out["input"].contains("observables");
    std::vector<std::vector<std::string>> keys;
    if (!r.selected)
        keys.resize(r.count, std::vector<std::string>(r.count));
    else
        out["thermal_response"]["selected_susceptibilities"] = json::array();
    for (int i = 0; i < r.count; ++i) {
        auto name = multi ? "observable_" + std::to_string(i) : "observable";
        auto q = column(i + 1);
        q.erase(q.begin());
        put(name, q);
        if (multi) {
            out["thermal_response"]["names"].push_back(cfg.probes[i].at("name"));
            out["thermal_response"]["expectation_keys"].push_back(name);
        }
        for (int j = i; j < r.count; ++j) {
            auto index = r.pair(i + 1, j + 1);
            if (index < 0)
                continue;
            q = column(index);
            q.erase(q.begin());
            if (i == j)
                for (auto &x : q)
                    x *= 2;
            auto k = multi ? susceptibility_key(i,j) : "susceptibility";
            if (r.selected)
                out["thermal_response"]["selected_susceptibilities"].push_back({i,j,k});
            else
                keys[i][j] = keys[j][i] = k;
            put(k, q);
        }
    }
    if (multi) {
        if (!r.selected)
            out["thermal_response"]["susceptibility_keys"] = keys;
        out["thermal_response"]["known_order"] = p - 1;
    }
}

template <class T>
json solve(const json &input, const Settings &cfg, PreparedSpins<T> &m, const SeriesRing<T> &ring,
           Space &shared, bool currents, Progress progress) {
    auto start = Clock::now();
    Evaluator<T> engine(m, ring, shared, cfg.reference, currents);
    auto sum = ring.zero(), err = ring.zero();
    for (auto &s : engine.local)
        for (std::size_t k = 0; k < sum.size(); ++k)
            accumulate<T>(sum[k], err[k], s.log_z[k]);
    for (const auto &log : engine.scalar_logs)
        for (std::size_t k = 0; k < sum.size(); ++k)
            accumulate<T>(sum[k], err[k], log[k]);
    auto prep = seconds(start);
    auto stats = linked(
        cfg, m, ring, shared, std::move(progress), {},
        [&](const Cluster &c, Space &space) { return engine.finite(c, space); },
        [&](const Cluster &, const Row<T> &w, Space &, std::size_t copies) {
            for (std::size_t t = 0; t < sum.size(); ++t)
                accumulate<T>(sum[t], err[t], w[t] * copies);
        });
    for (std::size_t t = 0; t < sum.size(); ++t)
        sum[t] += err[t];
    stats.phases["moments"] = prep;
    json out = {{"backend", "high_temperature"},
                {"algorithm", "clusters"},
                {"software_version", GLC_VERSION},
                {"input", input},
                {"model", input.at("model").value("name", "classical")},
                {"sites_per_cell", m.sites.size()},
                {"computed_order", cfg.order},
                {"classical", m.info},
                {"cluster_count", stats.clusters},
                {"worker_threads", cfg.limits.threads},
                {"enumeration", encode_enumeration(stats.enumeration)},
                {"forbidden_weight_relative_residual", stats.residual},
                {"phase_seconds", stats.phases}};
    if constexpr (!std::is_same_v<T, Real>) {
        out["arithmetic"] = "rational";
        out["coefficient_encoding"] = "reduced_fraction";
        out["schema_version"] = 2;
    } else
        out["arithmetic"] = "floating";
    if (m.info.contains("symmetry")) {
        auto &report = out["symmetry"] = m.info.at("symmetry");
        report["enabled"] = true;
        report["passes"]["thermal"] = m.info.at("symmetry");
    }
    output(out, sum, m, ring, cfg);
    return out;
}

template <class T>
json renormalized(const json &input, const Settings &cfg, PreparedSpins<T> &model,
                  const SeriesRing<T> &ring, Space &shared, Progress progress) {
    Space support{cfg.limits.max_support_workspace_bytes};
    auto tick = Clock::now();
    blocks::Geometry geo(model, support);
    std::optional<blocks::VectorLayout<T>> layout;
    if (model.signs != int(model.sites.size()))
        layout.emplace(model, geo, cfg.order, support);
    const auto *axes = layout ? &*layout : nullptr;
    bool bipartite = geo.bipartite();
    blocks::Factorials factorial;
    blocks::Catalogue graphs(model.links.empty() ? 0 : cfg.order, bipartite,
                             cfg.limits.cluster_limit(), support, progress, cfg.limits.threads);
    json phases = {{"generation", seconds(tick)}};
    tick = Clock::now();
    blocks::Walks walks(geo, cfg.order, support);
    blocks::Polynomial phi = blocks::compile(graphs, geo, walks, factorial, cfg, support, axes);
    phases["embedding_and_multiplicities"] = seconds(tick);
    tick = Clock::now();
    blocks::Dressing<T> engine(model, geo, ring, shared, phi, factorial, axes, cfg);
    auto sum = engine.solve();
    phases["dressing"] = seconds(tick);
    auto &info = model.info;
    if (cfg.legacy_renormalized)
        info["experimental"] = true;
    info["bipartite"] = bipartite;
    info["placement"] = geo.uniform() ? "walks" : "weighted";
    info["walk_product_dimension"] = walks.dimension;
    info["blocks_by_size"] = graphs.histogram;
    if constexpr (std::is_same_v<T, Real>)
        info["dressing_bits"] = std::numeric_limits<blocks::Guarded>::digits;
    if (axes) {
        info["component_reflections"] = axes->reflected;
        info["component_sums"] = phi.decorations;
        info["cartesian_vertices"] = axes->vertices.size();
        info["directed_matrices"] = axes->matrices.size();
    }
    info["polynomial_accumulator"] = blocks::Accumulator::backend;
    info["monomials"] = phi.terms.size();
    info["streamed_block_terms"] = engine.streamed;
    info["cached_vertex_products"] = engine.products.size();
    info["multiplicity_terms"] = phi.assignments;
    info["support_bytes_estimate"] = support.peak;
    info["local_bytes_estimate"] = shared.peak;
    json out = {{"backend", "high_temperature"},
                {"algorithm", cfg.legacy_renormalized ? "experimental_renormalized" : "renormalized"},
                {"software_version", GLC_VERSION},
                {"input", input},
                {"model", input.at("model").value("name", "classical")},
                {"sites_per_cell", model.sites.size()},
                {"computed_order", cfg.order},
                {"classical", info},
                {"cluster_count", graphs.count},
                {"cluster_limit_counts", "simple blocks"},
                {"worker_threads", cfg.limits.threads},
                {"phase_seconds", phases}};
    if constexpr (!std::is_same_v<T, Real>) {
        out["arithmetic"] = "rational";
        out["coefficient_encoding"] = "reduced_fraction";
        out["schema_version"] = 2;
    } else
        out["arithmetic"] = "floating";
    if (info.contains("symmetry"))
        out["symmetry"] = info["symmetry"];
    output(out, sum, model, ring, cfg);
    return out;
}

template <class T>
json run(const json &input, const Settings &cfg, Progress progress, bool inspect) {
    Space shared{cfg.limits.max_dense_workspace_bytes};
    const auto start = Clock::now();
    SeriesRing<T> ring(cfg.order, int(cfg.probes.size()), cfg.degree, shared, cfg.selected);
    PreparedSpins<T> model(input.at("model"), cfg, shared);
    const bool currents = !cfg.renormalized && !cfg.reference && cfg.xy_currents && xy_eligible(model);
    if (cfg.renormalized) {
        model.info["kernel"] = model.signs == int(model.sites.size())
                                   ? "renormalized_scalar" : "renormalized_vector";
    } else if (currents)
        model.info["kernel"] = "xy_currents";
    symmetry_plan(input.at("model"), cfg, model, inspect);
    if (inspect)
        return model.info;
    auto prep = seconds(start);
    auto result = cfg.renormalized
                      ? renormalized(input, cfg, model, ring, shared, std::move(progress))
                      : solve(input, cfg, model, ring, shared, currents, std::move(progress));
    result["phase_seconds"]["projection"] = prep;
    return result;
}
} // namespace glc::classical

namespace glc {
json classical_json(const json &input, int override_order, Progress progress, bool inspect,
                    bool covariance_only) {
    classical::Settings cfg(input, override_order);
    const auto arithmetic = input.at("expansion").value("arithmetic", "floating");
    if (arithmetic == "floating") {
        auto regular = [&] {
            auto out = classical::run<Real>(input, cfg, progress, inspect);
            if (!inspect && input.contains("spatial_susceptibilities"))
                classical::kubo(out, input, cfg, progress);
            return out;
        };
        if (!input.contains("static_structure"))
            return regular();
        auto extra = classical::spatial(input, cfg, progress, inspect);
        if (covariance_only)
            return extra;
        auto out = regular();
        if (extra["static_calculation"]["classical"].contains("symmetry"))
            out["symmetry"]["passes"]["static_structure"] =
                extra["static_calculation"]["classical"]["symmetry"];
        if (!inspect) {
            out["series"].update(extra.at("series"));
            for (const auto *key : {"static_structure", "static_calculation"})
                out[key] = std::move(extra.at(key));
        }
        return out;
    }
    if (arithmetic != "rational")
        throw std::invalid_argument("unknown classical arithmetic");
#ifdef GLC_WITH_EXACT
    return classical::run<mpq_class>(input, cfg, std::move(progress), inspect);
#else
    throw std::invalid_argument("rebuild with -DGLC_WITH_EXACT=ON for rational arithmetic");
#endif
}
} // namespace glc
