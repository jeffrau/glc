#include "glc/clusters.hpp"
#include "inventory_budget.hpp"
#include "local_space.hpp"
#include "pair_jobs.hpp"
#include <stdexcept>
#include <string>

using namespace glc;

static void require(bool ok) {
    if (!ok)
        throw std::runtime_error("native resource limit check failed");
}

template <class E, class F> void fails(F f, const char *why) {
    try {
        f();
    } catch (const E &e) {
        require(std::string(e.what()).find(why) != std::string::npos);
        return;
    }
    throw std::runtime_error("expected a resource error");
}

int main() {
    Limits l;
    require(!l.max_states && !l.max_clusters);
    static_assert(Limits::default_workspace_bytes > 0);
    detail::inventory_budget budget{96};
    budget.take(2, 48);
    require(budget.remaining == 0);
    fails<std::length_error>([&] { budget.take(1, 1); }, "max_support_workspace_bytes");
    budget.remaining = SIZE_MAX;
    fails<std::length_error>([&] { budget.take(SIZE_MAX, 2); }, "max_support_workspace_bytes");
    require(budget.remaining == SIZE_MAX);
    Model spin;
    spin.atoms.emplace_back();
    std::vector<Site> sites;
    for (int i = 0; i < 21; ++i)
        sites.push_back({{i, 0, 0}, 0});
    // Only strides are stored. This is deliberately above the old default.
    require(Basis(spin, sites, l).size == (1 << 21));
    l.max_states = 1 << 20;
    fails<std::runtime_error>([&] { Basis b(spin, sites, l); }, "max_states");
    l.max_states = 1 << 22;
    require(Basis(spin, sites, l).size == (1 << 21));
    l.max_states.reset();
    for (int i = 21; i < 32; ++i)
        sites.push_back({{i, 0, 0}, 0});
    fails<std::overflow_error>([&] { Basis b(spin, sites, l); }, "index range");

    // Compact tuples can address the same product with no full lookup.
    OperatorModel blocks;
    auto &site = blocks.sites.emplace_back();
    site.h0 = Matrix::Zero(2, 2);
    site.h0(1, 1) = 1;
    site.v = Matrix::Zero(2, 2);
    auto compiled = compile_local(blocks);
    local_detail::Space tiny(compiled, sites, {}, {}, 0, 2, l, false);
    require(tiny.direct.empty() && tiny.size() == 1);
    fails<std::overflow_error>(
        [&] { local_detail::Space full(compiled, sites, {}, {}, 0, 2, l, true); }, "index range");

    // An unrepresentable direct projector estimate should cause a singleton
    // batch. A hard user budget still requires a conservative proof.
    Prepared p;
    p.model = &spin;
    auto estimate = [&] {
        return pair_detail::workspace_estimate(p, {}, sites, {}, 4, l, true);
    };
    require(estimate() == Limits::default_workspace_bytes);
    l.max_pair_workspace_bytes = 1 << 20;
    fails<std::length_error>(estimate, "max_pair_workspace_bytes");

    sites.resize(18);
    l.max_support_workspace_bytes = 2048;
    local_detail::Space sparse(compiled, sites, {}, {}, 0, 2, l, false);
    require(sparse.direct.empty() && sparse.size() == 1);
    fails<std::length_error>(
        [&] { local_detail::Space full(compiled, sites, {}, {}, 0, 2, l, true); },
        "max_local_workspace_bytes");
    l.compact_states = false;
    fails<std::length_error>(
        [&] { local_detail::Space full(compiled, sites, {}, {}, 0, 2, l, false); },
        "max_support_workspace_bytes");
    fails<std::length_error>([] { detail::check_support(SIZE_MAX, 2, SIZE_MAX); },
                             "max_support_workspace_bytes");
}
