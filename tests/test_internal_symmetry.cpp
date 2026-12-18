#include "local_space.hpp"
#include <iostream>
#include <random>

using namespace glc;
using namespace glc::local_detail;
namespace {
// Enumerate every product tuple, including spectators and outside levels.
// Use absolute rather than vacuum-relative charges. All energies are integers.
bool exhaustive(const CompiledModel &model, const std::vector<Site> &sites, int sectors) {
    std::map<std::vector<int64_t>, int> seen;
    int count = 1;
    for (auto s : sites)
        count *= int(model.frames[s.basis].energies.size());
    for (int state = 0; state < count; ++state) {
        std::vector<int64_t> key(1 + model.internal_sectors.size());
        int n = state, excitations = 0;
        bool outside = false;
        for (auto site : sites) {
            const auto &f = model.frames[site.basis];
            int x = n % f.energies.size();
            n /= f.energies.size();
            if (x) {
                ++excitations;
                outside |= std::find(f.retained.begin(), f.retained.end(), x) == f.retained.end();
            }
            key[0] += int64_t(f.energies[x].real());
            for (size_t k = 0; k < model.internal_sectors.size(); ++k)
                key[1 + k] += model.internal_sectors[k].charges[site.basis][x];
        }
        for (size_t k = 0; k < model.internal_sectors.size(); ++k) {
            auto d = model.internal_sectors[k].modulus;
            if (d)
                key[1 + k] = ((key[1 + k] % d) + d) % d;
        }
        int grade = outside || excitations > sectors ? 3 : excitations;
        if (seen.emplace(key, grade).first->second != grade)
            return false;
    }
    return true;
}

void check_tables() {
    std::mt19937 rng(1729);
    int pass = 0, fail = 0;
    for (int trial = 0; trial < 400; ++trial) {
        CompiledModel m;
        m.internal_sectors.resize(1 + rng() % 3);
        for (auto &s : m.internal_sectors)
            s.modulus = rng() % 2 ? 0 : 2 + rng() % 5;
        Real high = 0;
        for (int a = 0; a < 3; ++a) {
            auto &f = m.frames.emplace_back();
            int d = 3 + rng() % 3;
            f.energies.resize(d);
            f.energies[0] = -8;
            for (int i = 1; i < d; ++i) {
                f.energies[i] = f.energies[i - 1] + Real(1 + rng() % 2);
                if (i == 1 || rng() % 3 == 0) {
                    f.retained.push_back(i);
                    high = std::max(high, (f.energies[i] - f.energies[0]).real());
                }
            }
            for (auto &s : m.internal_sectors) {
                auto &q = s.charges.emplace_back();
                for (int i = 0; i < d; ++i)
                    q.push_back(int(rng() % 5) - 2);
                if (trial % 5 == 0)
                    q[0] = std::numeric_limits<int>::min();
                if (trial % 7 == 0)
                    q[1] = std::numeric_limits<int>::max();
            }
        }
        std::vector<Site> sites;
        for (int i = 0, n = 2 + rng() % 5; i < n; ++i)
            sites.push_back({{i}, int(rng() % 3)});
        for (int sectors : {1, 2}) {
            ChargeCheck stats;
            bool result = stats.prove(m, sites, sectors, high, 64 << 20);
            if (stats.limited || result != exhaustive(m, sites, sectors))
                throw std::runtime_error("charge table disagrees with product enumeration");
            result ? ++pass : ++fail;
            ChargeCheck small;
            if (small.prove(m, sites, sectors, high, 1) || !small.limited)
                throw std::runtime_error("insufficient space must decline the proof");
        }
    }
    if (pass < 100 || fail < 100)
        throw std::runtime_error("poor coverage of both outcomes");
    std::cout << pass << " separated and " << fail << " unresolved charge tables\n";
}
} // namespace

// Independent check of total-spin products by counting magnetic states.
// Multiplicity(J) = count(M=J) - count(M=J+1) in every (energy, grade).
// The oracle never uses the triangle rule or the proof's energy cutoff.
void test_spin_products() {
    std::mt19937 rng(10399);
    int pass = 0, fail = 0;
    for (int trial = 0; trial < 250; ++trial) {
        CompiledModel model;
        auto plan = std::make_shared<RepresentationPlan>();
        plan->su2 = true;
        model.representations = plan;
        std::vector<Site> sites;
        std::vector<Labels> projections;
        int size = 1;
        for (int a = 0, n = 2 + rng() % 3; a < n; ++a) {
            sites.push_back({{a}, a});
            auto &f = model.frames.emplace_back();
            auto &p = plan->packets.emplace_back();
            auto &label = plan->packet_of.emplace_back();
            auto &m = projections.emplace_back();
            for (int e = 0; e <= 2; ++e) {
                int spin = e ? int(rng() % 3) : 0;
                p.emplace_back().twice_j = 2 * spin;
                for (int z = -spin; z <= spin; ++z) {
                    int i = int(m.size());
                    if (e == 1)
                        f.retained.push_back(i);
                    m.push_back(z);
                    label.push_back(e);
                    p[e].levels.push_back(i);
                }
            }
            size *= int(m.size());
            f.energies.resize(m.size());
            for (int i = 0; i < int(m.size()); ++i)
                f.energies[i] = label[i] - 3;
        }
        std::map<std::pair<int, int>, std::array<int, 10>> counts;
        for (int mask = 0; mask < size; ++mask) {
            int r = mask, energy = 0, grade = 0, z = 0;
            for (int a = 0; a < int(sites.size()); ++a) {
                int d = int(projections[a].size()), i = r % d;
                r /= d;
                z += projections[a][i];
                int gap = plan->packet_of[a][i];
                energy += gap;
                grade = gap == 2 ? 3 : std::min(3, grade + gap);
            }
            if (z >= 0)
                ++counts[{energy, grade}][z];
        }
        std::set<std::pair<int, int>> seen;
        bool expected = true;
        for (auto &[eg, m] : counts)
            for (int j = 0; j < 9; ++j)
                if (m[j] > m[j + 1] && !seen.emplace(eg.first, j).second)
                    expected = false;
        RepresentationCheck stats;
        auto result = stats.prove(model, sites, 2, 64 << 20);
        if (result != expected || stats.limited || !stats.comparisons)
            throw std::runtime_error("total-spin proof disagrees with magnetic state counts");
        result ? ++pass : ++fail;
        RepresentationCheck tiny;
        if (tiny.prove(model, sites, 2, 1) || !tiny.limited)
            throw std::runtime_error("spin products must respect the table budget");
    }
    if (pass < 5 || fail < 5)
        throw std::runtime_error("missing spin product controls");
    std::cout << pass << " separated and " << fail << " unresolved total-spin products\n";
}

void test_automatic_spin() {
    Block b;
    b.spins.resize(4);
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            b.internal_bonds.push_back(
                {i, j, {}, (i / 2 == j / 2 ? 1.L : .75L) * Tensor::Identity()});
    OperatorModel m;
    m.sites = {b.compile()};
    m.exchange(0, 3, 0, 0, {1}, .5L * Tensor::Identity());

    LocalRequest request;
    request.pairs = request.excitations = true;
    auto automatic = local_expansion(m, 2, request);
    if (!automatic.compiled.representations || !automatic.compiled.representations->su2 ||
        automatic.compiled.internal_sectors.empty() || automatic.representation_certificates != 2)
        throw std::runtime_error("missing automatic total-spin fallback");
    request.internal_symmetry.mode = InternalSymmetry::Mode::su2;
    auto forced = local_expansion(m, 2, request);
    if (forced.representation_certificates != automatic.representation_certificates ||
        forced.ground.energy.c != automatic.ground.energy.c)
        throw std::runtime_error("automatic and explicit spin results differ");
    request.internal_symmetry.mode = InternalSymmetry::Mode::off;
    try {
        (void)local_expansion(m, 2, request);
        throw std::runtime_error("disabled selection rule still used");
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find("resonance in sector 2") == std::string::npos)
            throw;
    }
    // A perturbation smaller than the resonance tolerance must prevent
    // the proof even though the isolated block still has good spin.
    auto &v = m.products.back();
    v.coefficient = std::nextafter(v.coefficient.real(), 1.L);
    auto declined = compile_local(m, {}, false, true, LocalRequest{}.internal_symmetry);
    if (declined.representations || declined.internal_sectors.empty())
        throw std::runtime_error("one-ulp anisotropy did not preserve only the charge test");
}

void test_joint_leakage() {
    const std::vector<Real> energies{0, 1, 1};
    Sparse v(3, 3);
    v.insert(2, 1) = .125L;
    v.insert(1, 2) = .125L;
    v.makeCompressed();
    // Deliberately lie about the forbidden block. Its nonzero numerator
    // must still trigger the independent numerical guard.
    try {
        (void)finite_sector_frame(energies, v, {1}, {1}, 1, {}, {}, {}, {}, nullptr, true);
    } catch (const std::runtime_error &err) {
        if (std::string(err.what()).find("leakage") != std::string::npos)
            return;
        throw;
    }
    throw std::runtime_error("forbidden-block leakage was accepted");
}

int main() {
    test_joint_leakage();
    check_tables();
    test_spin_products();
    test_automatic_spin();
}
