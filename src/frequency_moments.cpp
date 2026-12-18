#include "glc/frequency_moments.hpp"
#include "compensated_sum.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory_resource>
#include <unordered_map>

namespace glc {
namespace {
using Resource = std::pmr::memory_resource;

// Account for both live layers, contraction accumulators and cached local actions.
struct Budget final : Resource {
    std::size_t limit, live = 0, peak = 0;
    explicit Budget(std::size_t bytes) : limit(bytes) {}
    void *do_allocate(std::size_t bytes, std::size_t alignment) override {
        if (bytes > limit - live)
            throw std::length_error("frequency moments exceed max_support_workspace_bytes");
        auto *p = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        live += bytes;
        peak = std::max(peak, live);
        return p;
    }
    void do_deallocate(void *p, std::size_t bytes, std::size_t alignment) override {
        live -= bytes;
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
    }
    bool do_is_equal(const Resource &other) const noexcept override {
        return this == &other;
    }
};

Cell translate(Cell a, Cell b, int sign) {
    for (int i = 0; i < 3; ++i) {
        auto x = std::int64_t(a[i]) + sign * std::int64_t(b[i]);
        if (x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max())
            throw std::overflow_error("frequency moment translation overflow");
        a[i] = int(x);
    }
    return a;
}

struct Sum {
    Complex value{}, correction{};
    void add(Complex x) {
        detail::add_compensated(value, correction, x);
    }
    Complex total() const {
        Complex x = value + correction;
        if (!std::isfinite(x.real()) || !std::isfinite(x.imag()))
            throw std::overflow_error("nonfinite frequency moment or operator coefficient");
        return x;
    }
};

// Orthogonal Hermitian basis for any local dimension d, with integer entries.
// Code i*d+j labels X_ij (i<j), Y_ji (i>j), and diag(1,...,1,-i,0,...)
// for i=j>0. Zero is the identity and drops out of the operator support.
Real norm2(int d, int code) {
    const int i = code / d, j = code % d;
    return (i == j ? Real(i) * (i + 1) : Real(2)) / d;
}

template <class Element, class Emit> void decompose(int d, Element element, Emit emit) {
    Sum trace;
    for (int i = 0; i < d; ++i) {
        const auto diag = element(i, i);
        trace.add(diag);
        Sum contrast;
        for (int j = 0; j < i; ++j) {
            // Subtract before summation so a constant shift cancels locally.
            contrast.add(element(j, j) - diag);
            auto u = element(j, i), v = element(i, j);
            emit(j * d + i, (u + v) * Real(.5));
            emit(i * d + j, (u - v) * Complex(0, Real(.5)));
        }
        if (i)
            emit(i * d + i, contrast.total() / (Real(i) * (i + 1)));
    }
    emit(0, trace.total() / Real(d));
}

// Coefficients of A times one local basis matrix. No d^4 multiplication table.
using Expansion = std::pmr::vector<std::pair<int, Complex>>;
Expansion multiply(const Matrix &a, int code, Resource *pool) {
    const int d = int(a.rows()), i = code / d, j = code % d;
    Expansion out(pool);
    decompose(
        d,
        [&](int r, int c) -> Complex {
            if (!code)
                return a(r, c);
            if (i == j)
                return c > i ? Complex{} : a(r, c) * (c == i ? -Real(i) : Real(1));
            if (c == i)
                return a(r, j) * (i < j ? Complex(1) : Complex(0, -1));
            if (c == j)
                return a(r, i) * (i < j ? Complex(1) : Complex(0, 1));
            return {};
        },
        [&](int k, Complex v) {
            if (v != Complex{})
                out.emplace_back(k, v);
        });
    return out;
}

using Codes = std::pair<int, int>;
template <class Emit>
void product(const FactoredOperator &op, Codes input, Resource *pool, Emit emit) {
    for (const auto &f : op.factors) {
        auto left = multiply(f.left, input.first, pool);
        if (op.sites.size() == 1) {
            for (auto [a, x] : left)
                emit(Codes{a, 0}, f.c * x);
        } else {
            auto right = multiply(f.right, input.second, pool);
            for (auto [a, x] : left)
                for (auto [b, y] : right)
                    emit(Codes{a, b}, f.c * x * y);
        }
    }
}

struct Action {
    const FactoredOperator *op;
    std::pmr::map<Codes, std::pmr::vector<std::pair<Codes, Real>>> cache;
    Action(const FactoredOperator &term, Resource *pool) : op(&term), cache(pool) {}
    const auto &apply(Codes in) {
        auto [it, fresh] = cache.try_emplace(in);
        if (fresh) {
            auto *pool = cache.get_allocator().resource();
            std::pmr::map<Codes, Sum> terms(pool);
            product(*op, in, pool, [&](Codes out, Complex c) { terms[out].add(c); });
            // For Hermitian H and basis string P, PH=(HP)^dagger.
            // Thus i[H,P] has real coefficients -2 Im(HP).
            for (const auto &[out, c] : terms) {
                Real v = -2 * c.total().imag();
                if (v != 0 && out != Codes{})
                    it->second.emplace_back(out, v);
            }
        }
        return it->second;
    }
};

struct Letter {
    Site site;
    int code;
    bool operator==(const Letter &) const = default;
};
using Word = std::pmr::vector<Letter>;
struct Hash {
    std::size_t operator()(const Word &w) const noexcept {
        std::size_t h = 0;
        auto add = [&](int x) { h ^= std::size_t(x) + 0x9e3779b9 + (h << 6) + (h >> 2); };
        for (const auto &l : w) {
            for (int x : l.site.cell)
                add(x);
            add(l.site.basis);
            add(l.code);
        }
        return h;
    }
};
int find(const Word &w, Site site) {
    for (const auto &l : w)
        if (l.site == site)
            return l.code;
    return 0;
}
void put(Word &w, Site site, int code) {
    auto it = std::lower_bound(w.begin(), w.end(), site,
                               [](const Letter &l, Site s) { return l.site < s; });
    if (it != w.end() && it->site == site) {
        if (code)
            it->code = code;
        else
            w.erase(it);
    } else if (code)
        w.insert(it, Letter{site, code});
}

struct Source {
    int component;
    Cell origin;
    Sum amplitude;
};
using Sources = std::pmr::vector<Source>;
using Layer = std::pmr::unordered_map<Word, Sources, Hash>;

// Store one word per translation class. Keep the actual location of every
// amplitude relative to the probe, even if a commutator removed its first site.
void insert(Layer &layer, Word &word, const Sources &from, Complex scale) {
    if (word.empty() || scale == Complex{})
        return;
    Cell shift = word.front().site.cell;
    for (auto &l : word)
        l.site.cell = translate(l.site.cell, shift, -1);
    auto &dest = layer.try_emplace(std::move(word)).first->second;
    for (auto &x : from) {
        auto origin = translate(x.origin, shift, 1);
        auto it = std::find_if(dest.begin(), dest.end(), [&](const Source &s) {
            return s.component == x.component && s.origin == origin;
        });
        if (it == dest.end()) {
            dest.push_back({x.component, origin, {}});
            it = std::prev(dest.end());
        }
        it->amplitude.add(scale * x.amplitude.total());
    }
}

struct Engine {
    const CompiledModel &model;
    std::size_t order;
    Budget budget;
    Layer current;
    std::pmr::vector<Action> terms;
    std::pmr::vector<std::pmr::vector<std::pair<int, int>>> incident;
    std::pmr::map<HoppingKey, std::pmr::vector<Sum>> sums;
    FrequencyResult result;

    Engine(const CompiledModel &m, std::size_t n, std::size_t bytes)
        : model(m), order(n), budget(bytes), current(&budget), terms(&budget), incident(&budget),
          sums(&budget) {
        if (!m.thermal)
            throw std::invalid_argument(
                "frequency moments require compile_local with thermal=true");
        if (n >= bytes / sizeof(Sum))
            throw std::length_error("frequency moments exceed max_support_workspace_bytes");
        result.physical_spins = m.physical_spins;
        for (const auto &site : m.model.sites) {
            int d = site.dimension();
            if (d < 2 || d > std::numeric_limits<int>::max() / d)
                throw std::length_error(
                    "local operator basis exceeds frequency moment index range");
        }
        incident.resize(m.model.sites.size());
        terms.reserve(m.terms.size());
        for (auto &op : m.terms) {
            for (int i = 0; i < int(op.sites.size()); ++i)
                incident.at(op.sites[i].basis).emplace_back(int(terms.size()), i);
            terms.emplace_back(op, &budget);
        }
    }
    int dim(Site s) const {
        return model.model.sites.at(s.basis).dimension();
    }
    void channel(const std::string &name) {
        auto &names = result.channels;
        if (name.empty() || std::find(names.begin(), names.end(), name) != names.end())
            throw std::invalid_argument("frequency moments need unique nonempty probe names");
        names.push_back(name);
    }

    template <class Expand>
    void component(const std::vector<Site> &sites, const Vec3 &position, const std::string &id,
                   Expand expand) {
        if (!position.allFinite() || (sites.size() != 1 && sites.size() != 2) ||
            sites.front().cell != Cell{} || (sites.size() == 2 && sites.front() == sites.back()))
            throw std::invalid_argument("invalid frequency probe support or position");
        for (auto s : sites) {
            (void)dim(s);
            for (int i = model.model.dimension; i < 3; ++i)
                if (s.cell[i])
                    throw std::invalid_argument("frequency probe outside periodic dimensions");
        }
        const int index = int(result.components.size());
        result.components.push_back({int(result.channels.size()) - 1, id, position});
        Sources source(&budget);
        source.push_back({index, {}, {1, {}}});
        Sum trace;
        expand([&](Codes codes, Complex value) {
            if (value == Complex{})
                return;
            if (codes == Codes{}) {
                trace.add(value);
                return;
            }
            Word word(&budget);
            put(word, sites[0], codes.first);
            if (codes.second)
                put(word, sites[1], codes.second);
            insert(current, word, source, value);
        });
        result.means.push_back(trace.total());
    }
    void add(const LocalProbe &probe) {
        channel(probe.name);
        if (probe.components.empty())
            throw std::invalid_argument("empty frequency probe");
        for (auto &c : probe.components)
            component(c.op.sites, c.position, c.id, [&](auto emit) {
                // In the thermal frame the local basis is unchanged. A probe
                // need not itself be Hermitian, e.g. a ladder operator.
                if (c.op.factors.empty() || !c.op.filters.empty())
                    throw std::invalid_argument("expected unfiltered local probe factors");
                for (auto &f : c.op.factors) {
                    int a = dim(c.op.sites[0]), b = c.op.sites.size() == 2 ? dim(c.op.sites[1]) : 0;
                    if (f.left.rows() != a || f.left.cols() != a || f.right.rows() != b ||
                        f.right.cols() != b || !f.left.allFinite() || !f.right.allFinite() ||
                        !std::isfinite(std::abs(f.c)))
                        throw std::invalid_argument("invalid local frequency probe factor");
                }
                product(c.op, {}, &budget, emit);
            });
    }
    void add(const Model &m, const Observable &probe) {
        channel(probe.name);
        if (!probe.enabled)
            throw std::invalid_argument("disabled frequency probe");
        probe.validate(m);
        for (int a = 0; a < int(probe.onsite.size()); ++a) {
            auto &op = probe.onsite[a];
            if (op.isZero(0))
                continue;
            component({{{}, a}}, m.atoms[a].position, "spin_" + std::to_string(a), [&](auto emit) {
                for (auto [code, c] : multiply(op, 0, &budget))
                    emit(Codes{code, 0}, c);
            });
        }
        for (int k = 0; k < int(probe.bonds.size()); ++k) {
            auto &op = probe.bonds[k];
            if (op.isZero(0))
                continue;
            auto &link = m.bonds[k];
            Site a{{}, link.a}, b{link.displacement, link.b};
            Vec3 midpoint = m.atoms[link.a].position + m.atoms[link.b].position;
            for (int i = 0; i < 3; ++i)
                midpoint[i] += link.displacement[i];
            component({a, b}, midpoint / 2, "bond_" + std::to_string(k), [&](auto emit) {
                const int l = dim(a), r = dim(b);
                // The left site is the fastest product index.
                std::pmr::vector<Complex> tmp(std::size_t(op.size()), &budget);
                for (int i = 0; i < r; ++i)
                    for (int j = 0; j < r; ++j)
                        decompose(
                            l, [&](int u, int v) { return op(u + l * i, v + l * j); },
                            [&](int x, Complex c) { tmp[(std::size_t(x) * r + i) * r + j] = c; });
                for (int x = 0; x < l * l; ++x)
                    decompose(
                        r, [&](int i, int j) { return tmp[(std::size_t(x) * r + i) * r + j]; },
                        [&](int y, Complex c) { emit(Codes{x, y}, c); });
            });
        }
    }

    Layer advance() {
        Layer next(&budget);
        for (auto &[word, sources] : current)
            for (const auto &letter : word)
                for (auto [t, side] : incident[letter.site.basis]) {
                    auto &action = terms[t];
                    auto &sites = action.op->sites;
                    Cell origin = translate(letter.site.cell, sites[side].cell, -1);
                    Site a{origin, sites[0].basis};
                    int x = find(word, a);
                    if (side == 1 && x)
                        continue; // Both endpoints occupied. Already visited.
                    Site b{};
                    int y = 0;
                    if (sites.size() == 2) {
                        b = {translate(origin, sites[1].cell, 1), sites[1].basis};
                        y = find(word, b);
                    }
                    for (auto [codes, scale] : action.apply({x, y})) {
                        Word child(&budget);
                        child.reserve(word.size() + 1);
                        child.assign(word.begin(), word.end());
                        put(child, a, codes.first);
                        if (sites.size() == 2)
                            put(child, b, codes.second);
                        insert(next, child, sources, scale);
                    }
                }
        return next;
    }
    void clean(Layer &layer) {
        std::size_t count = 0;
        for (auto it = layer.begin(); it != layer.end();) {
            auto &v = it->second;
            std::erase_if(v, [](const auto &s) { return s.amplitude.total() == Complex{}; });
            count += v.size();
            if (v.empty())
                it = layer.erase(it);
            else
                ++it;
        }
        result.strings.push_back(layer.size());
        result.translated_strings.push_back(count);
    }

    void contract(const Layer &right, std::size_t power) {
        // At step p, current=(i L)^p Q. For power 2p+1 the other
        // column is (i L)^(p+1) Q, so remove one extra factor of i.
        for (auto &[word, left] : current) {
            auto it = right.find(word);
            if (it == right.end())
                continue;
            Real metric = 1;
            for (auto &l : word)
                metric *= norm2(dim(l.site), l.code);
            if (!(metric > 0) || !std::isfinite(metric))
                throw std::overflow_error("operator norm outside floating point range");
            for (const auto &x : left)
                for (const auto &y : it->second) {
                    HoppingKey key{x.component, y.component, translate(x.origin, y.origin, -1)};
                    auto &row = sums[key];
                    if (row.empty())
                        row.resize(order + 1);
                    Complex w = std::conj(x.amplitude.total()) * y.amplitude.total() * metric;
                    row[power].add(power % 2 ? w * Complex(0, -1) : w);
                }
        }
    }
    FrequencyResult run(Progress progress) {
        if (result.channels.empty())
            throw std::invalid_argument("frequency moments require probes");
        clean(current);
        for (std::size_t k = 0;; k += 2) {
            if (progress)
                progress(k / 2, current.size());
            contract(current, k);
            if (k == order)
                break;
            auto next = advance();
            clean(next);
            contract(next, k + 1);
            if (k + 1 == order) {
                if (progress)
                    progress(k / 2 + 1, next.size());
                break;
            }
            current = std::move(next);
        }
        for (auto &[key, row] : sums) {
            if (std::all_of(row.begin(), row.end(),
                            [](const auto &x) { return x.total() == Complex{}; }))
                continue;
            auto &out = result.connected[key];
            out.reserve(row.size());
            for (auto &x : row)
                out.push_back(x.total());
        }
        result.peak_workspace_bytes = budget.peak;
        return std::move(result);
    }
};
} // namespace

FrequencyResult frequency_moments(const CompiledModel &m, std::size_t n,
                                  const std::vector<LocalProbe> &probes, std::size_t bytes,
                                  Progress progress) {
    Engine engine(m, n, bytes);
    for (auto &p : probes)
        engine.add(p);
    return engine.run(std::move(progress));
}
FrequencyResult frequency_moments(const Model &m, std::size_t n,
                                  const std::vector<Observable> &probes, std::size_t bytes,
                                  Progress progress) {
    auto model = compile_local(OperatorModel::from_spins(m), {}, true);
    Engine engine(model, n, bytes);
    for (auto &p : probes)
        engine.add(m, p);
    return engine.run(std::move(progress));
}
} // namespace glc
