#include "local_space.hpp"
#include <cmath>
#include <stdexcept>

using namespace glc;
using namespace glc::local_detail;

namespace {
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

CompiledModel levels(int d) {
    OperatorModel m;
    auto &a = m.sites.emplace_back();
    a.h0 = Matrix::Zero(d, d);
    a.v = Matrix::Zero(d, d);
    for (int i = 1; i < d; ++i)
        a.h0(i, i) = i;
    return compile_local(m);
}

Space energy(const CompiledModel &m, const std::vector<Site> &sites, const std::vector<Action> &a,
             int n, Limits l = {}) {
    return Space(m, sites, a, {}, 0, n, l, false, 1, false, Limits::default_workspace_bytes, true);
}

template <class F> void expect_limit(F f, const char *what) {
    try {
        f();
    } catch (const std::exception &e) {
        require(std::string(e.what()).find(what) != std::string::npos, "wrong resource diagnostic");
        return;
    }
    throw std::runtime_error("expected resource diagnostic");
}

// Deliberately exercise the directed support seen by the internal kernel.
// A tiny one-way edge can survive a floating rotation. Using the forward
// BFS for both legs would erase the only closed walk in these examples.
void directed_walks() {
    for (int n = 2; n <= 8; ++n) {
        auto m = levels(n);
        std::vector<Site> sites{{{}, 0}};
        Matrix a = Matrix::Zero(n, n);
        const Real t = std::ldexp(1.L, -64);
        Real expected = t;
        for (int j = 0; j < n; ++j) {
            a((j + 1) % n, j) = t;
            if (j)
                expected *= -t / j;
        }
        FactoredOperator op{sites, {{1, a, {}}}, {}};
        std::vector<Action> actions{Action(op, {}, sites)};
        auto cut = energy(m, sites, actions, n);
        require(cut.vacuum && cut.size() == std::size_t(n), "missing reverse-only state");
        auto e = cut.streamed_vacuum_energy(actions);
        require(e.c == cut.assembled_vacuum_energy(actions).c,
                "directed energy differs from assembled");
        for (int k = 0; k < n; ++k)
            require(e.c[k] == 0, "spurious short vacuum walk");
        require(std::abs(e.c[n] / expected - 1) < 1e-15L, "lost directed vacuum walk");
        Limits l;
        l.max_states = n - 1;
        expect_limit([&] { energy(m, sites, actions, n, l); }, "max_states");
    }
}

// Two active sites and inert spectators force all three indexing routes.
// Complex phases distinguish transpose from adjoint. The repeated and
// cancelling actions also test duplicate coordinates on incoming rows.
void compare_embeddings() {
    auto m = levels(3);
    std::vector<Site> pair{{{}, 0}, {{1}, 0}};
    Matrix a = Matrix::Zero(3, 3), b = Matrix::Zero(3, 3);
    a(1, 0) = Complex(.5L, .25L);
    a(0, 1) = std::conj(a(1, 0));
    a(2, 1) = Complex(.25L, -.5L);
    a(1, 2) = std::conj(a(2, 1));
    a(2, 2) = -.25L;
    b(0, 1) = b(1, 0) = .25L;
    b(2, 0) = Complex(0, -.125L);
    b(0, 2) = std::conj(b(2, 0));
    b(1, 1) = .5L;
    FactoredOperator bond{pair, {{1, a, b}}, {}};
    FactoredOperator onsite{{pair[0]}, {{1, a, {}}}, {}};
    FactoredOperator other{{pair[1]}, {{1, b, {}}}, {}};
    std::vector<Action> actions{Action(bond, {}, pair), Action(onsite, {}, pair),
                                Action(other, {}, pair)};
    actions.push_back(actions[0]);
    actions.back().scale = -.25L;
    actions.push_back(actions[2]);
    actions.back().scale = -1;
    Limits l;
    l.compact_states = false;
    Space full(m, pair, actions, {}, 0, 8, l, false);
    // Independent triplet reference for the old tuple path.
    std::vector<Eigen::Triplet<Complex>> entries;
    for (int j = 0; j < 9; ++j)
        for (const auto &op : actions)
            op.apply(*full.tuples[j], [&](const State &x, Complex z) {
                entries.emplace_back(full.index.at(x), j, z);
            });
    Sparse v(9, 9);
    v.setFromTriplets(entries.begin(), entries.end());
    auto u = full.embed(actions);
    require(u.nonZeros() == v.nonZeros() && Matrix(u) == Matrix(v),
            "tuple assembly differs from triplets");
    std::array<int, 3> subset{0, 2, 7};
    auto selected = full.embed(actions, subset);
    for (int i = 0; i < 9; ++i) {
        bool keep = std::find(subset.begin(), subset.end(), i) != subset.end();
        require(keep ? Matrix(selected).col(i) == Matrix(v).col(i)
                     : selected.innerVector(i).nonZeros() == 0,
                "incorrect selected column");
    }
    auto ref = finite_ground(full.energies, v, {}, 8, false).first;
    for (int count : {2, 17, 21}) {
        auto sites = pair;
        for (int i = 2; i < count; ++i)
            sites.push_back({{i}, 0});
        for (int n = 0; n <= 8; ++n) {
            auto cut = energy(m, sites, actions, n);
            require(cut.vacuum.has_value(), "missed vacuum optimization");
            require((count == 2) == !cut.direct.empty() &&
                        (count == 17) == cut.sparse_rank.has_value() &&
                        (count == 21) == !cut.tuples.empty(),
                    "wrong vacuum lookup");
            auto e = cut.streamed_vacuum_energy(actions);
            auto assembled = cut.assembled_vacuum_energy(actions);
            for (int k = 0; k <= n; ++k)
                require(std::abs(e.c[k] - assembled.c[k]) < 1e-16L,
                        "complex streamed energy differs from assembled");
            for (int k = 0; k <= n; ++k)
                require(std::abs(e.c[k] - ref.c[k]) < 1e-16L,
                        "complex vacuum series differs from full product");
        }
    }
    l.compact_states = true;
    l.selection_rules = false;
    auto plain = energy(m, pair, actions, 6, l);
    require(!plain.vacuum, "selection rules disabled");
    auto base = finite_ground(plain.energies, plain.embed(actions), {}, 6, false).first;
    for (int k = 0; k <= 6; ++k)
        require(std::abs(base.c[k] - ref.c[k]) < 1e-16L,
                "unfiltered energy differs from full product");
    m.frames[0].energies[1] = 1e-18L;
    require(!energy(m, pair, actions, 6).vacuum, "unsafe denominator accepted");
}

void assembly_limits() {
    constexpr int d = 96;
    auto m = levels(d);
    std::vector<Site> sites{{{}, 0}};
    FactoredOperator op{sites, {{1, Matrix::Ones(d, d), {}}}, {}};
    std::vector<Action> actions{Action(op, {}, sites)};
    Limits l;
    l.max_support_workspace_bytes = 24000;
    Space plain(m, sites, actions, {}, 0, 2, l, false);
    expect_limit([&] { plain.embed(actions); }, "max_support_workspace_bytes");
    auto cut = energy(m, sites, actions, 2, l);
    Real expected = 0;
    for (int i = 1; i < d; ++i)
        expected -= 1.L / i;
    require(std::abs(cut.assembled_vacuum_energy(actions).c[2] - expected) < 1e-15L,
            "budgeted energy");
    // The odd middle edge now matters. The same matrix cannot fit.
    auto odd = energy(m, sites, actions, 3, l);
    auto streamed = odd.streamed_vacuum_energy(actions);
    auto control = energy(m, sites, actions, 3).assembled_vacuum_energy(actions);
    require(streamed.c == control.c, "odd middle edge was not streamed");
    expect_limit([&] { odd.assembled_vacuum_energy(actions); }, "max_support_workspace_bytes");
    l.max_support_workspace_bytes = 512;
    expect_limit([&] { energy(m, sites, actions, 2, l); }, "max_support_workspace_bytes");
}
} // namespace

int main() {
    directed_walks();
    compare_embeddings();
    assembly_limits();
}
