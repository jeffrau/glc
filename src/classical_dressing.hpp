#pragma once
#include "classical_diagrams.hpp"
#include <boost/multiprecision/cpp_bin_float.hpp>

namespace glc::classical::blocks {
template <class T> T convert(const Integer &x) {
#ifdef GLC_WITH_EXACT
    if constexpr (std::is_same_v<T, mpq_class>)
        return mpq_class(x.str());
    else
#endif
    {
        T value = 0;
        for (char c : x.str())
            value = value * 10 + (c - '0');
        return value;
    }
}

// Coefficients at one beta order in the existing thermal source algebra.
// This is also used for the product of two beta-independent bond factors.
// Successive cumulants grow factorially. Keep guard digits throughout
// the cancellation between rooted and unrooted diagrams. Model projection
// and the returned series still have the requested precision.
using Guarded = boost::multiprecision::number<
    boost::multiprecision::cpp_bin_float<192, boost::multiprecision::digit_base_2>>;
template <class Scalar> struct Dressing {
    using T = std::conditional_t<std::is_same_v<Scalar, Real>, Guarded, Scalar>;
    const SeriesRing<Scalar> &ring;
    Space &space;
    int p, w, types, nm;
    using Rows = std::vector<Row<T>>;
    Rows m, a, exponential, bare_vertices;
    const Polynomial &phi;
    const Factorials &fact;
    Rows factors, bond_prefix;
    std::vector<int> last_bonds;
    std::size_t streamed = 0;
    const VectorLayout<Scalar> *axes;
    Row<T> pressure, cumulant;
    struct Product {
        int dest, left, right, through;
    };
    std::vector<Product> products;
    struct Term {
        int order, vertices, value;
        Row<T> scale;
        struct Derivative {
            int at, rest, count;
        };
        std::vector<Derivative> derivatives;
    };
    std::vector<Term> terms;

    void add(T *dest, const T *x, const T *y, int scale = 1) const {
        for (int i = 0; i < w; ++i)
            if (x[i] != 0)
                for (int j = 0; j < w; ++j)
                    if (y[j] != 0) {
                        int k = ring.combine(i, j);
                        if (k >= 0)
                            dest[k] += x[i] * y[j] * scale;
                    }
    }
    void layer(T *dest, const Row<T> &x, const Row<T> &y, int n, int scale = 1) const {
        for (int i = 0; i <= n; ++i)
            add(dest, x.data() + i * w, y.data() + (n - i) * w, scale);
    }

    // Bare vertex series are derivatives of log <exp(beta f + x.s)>
    // at x=0. Here f includes the full projected on-site Hamiltonian and
    // probes. Distinguish one derivative in alpha, then expand the
    // identity dZ = Z d(log Z) by the multivariate product rule.
    void vector_sites(const PreparedSpins<Scalar> &model, const Settings &cfg) {
        SeriesRing<T> local(p, ring.count, ring.degree, space, cfg.selected);
        bare_vertices.resize(nm, Row<T>(ring.length));
        for (int t = 0; t < types; ++t) {
            const auto &s = model.sites[t];
            Channels<T> f(s.terms.size());
            for (std::size_t j = 0; j < f.size(); ++j)
                for (auto &[powers, value] : s.terms[j])
                    f[j][powers] = T(value);
            int base = axes->roots[t], stop = t + 1 < types ? axes->roots[t + 1] : nm;
            Space temp{space.limit - space.used};
            SiteMoments<T> measure(s.n, std::move(f), local, temp);
            auto &zero = bare_vertices[base];
            zero = measure.log_z;
            exponential[base][0] = 1;
            // Temporarily use m for the normalized moments. All right
            // factors are of strictly smaller rank than the derivative.
            for (int i = base + 1; i < stop; ++i) {
                auto &v = axes->vertices[i];
                m[i] = measure.normalized(v.powers, local);
                auto &value = bare_vertices[i];
                value = m[i];
                for (auto [left, right, choose] : v.splits)
                    if (right != base && choose)
                        for (int n = 0; n <= p - v.rank; ++n)
                            layer(value.data() + n * w, bare_vertices[left], m[right], n, -choose);
            }
            space.check(1, temp.peak, "isolated vertex moments");
        }
        // The constant term of a dressed vertex is the bare cumulant.
        for (int i = 0; i < nm; ++i)
            m[i] = bare_vertices[i];
    }

    void dress_vectors(int n) {
        int d = n * w;
        // E(z) = exp(sum A_alpha z^alpha). The Euler derivative with
        // respect to z multiplies a coefficient by its total rank.
        for (int i = 0; i < nm; ++i) {
            const auto &v = axes->vertices[i];
            if (!v.rank || v.rank > n)
                continue;
            T *e = exponential[i].data() + d;
            for (const auto &split : v.splits) {
                int k = axes->vertices[split.left].rank;
                for (int b = k; b <= n - (v.rank - k); ++b)
                    add(e, a[split.left].data() + b * w,
                        exponential[split.right].data() + (n - b) * w, k);
            }
            for (int j = 0; j < w; ++j)
                e[j] /= v.rank;
        }
        // M_alpha = sum_gamma kappa_(alpha+gamma) E_gamma. The
        // gamma=0 term was initialized with the bare vertex. There
        // is no binomial here: one cumulant joins all incident legs.
        for (int i = 0; i < nm; ++i) {
            for (auto [gamma, alpha, ignored] : axes->vertices[i].splits) {
                if (n + axes->vertices[alpha].rank > p)
                    continue;
                for (int b = axes->vertices[gamma].rank; b <= n; ++b)
                    add(m[alpha].data() + d, bare_vertices[i].data() + (n - b) * w,
                        exponential[gamma].data() + b * w);
            }
        }
        for (int base : axes->roots)
            for (int j = 0; j < w; ++j)
                pressure[d + j] += m[base][d + j];
    }

    // Consecutive keys often share whole runs of equal exchange factors.
    // Keep just the most recent product at each prefix length.
    Row<T> scale(const Monomial &key, const Integer &num) {
        int k = int(key.bonds.size()), v = int(key.vertices.size());
        int i = 0;
        while (i < k && i < int(last_bonds.size()) && key.bonds[i] == last_bonds[i])
            ++i;
        for (; i < k; ++i) {
            auto &next = bond_prefix[i + 1];
            std::fill(next.begin(), next.end(), 0);
            add(next.data(), bond_prefix[i].data(), factors[key.bonds[i]].data());
        }
        last_bonds = key.bonds;
        T weight = convert<T>(num) / convert<T>(fact.values[k] * fact.values[v]);
        Row<T> value = bond_prefix[k];
        for (auto &x : value)
            x *= weight;
        return value;
    }

    // At most one block with more than p/2 lines fits in a connected
    // diagram through order p. Root at that unique block. Each attachment
    // then consists entirely of the small blocks already summed in M.
    // Count the large block once, with no marked-vertex derivatives or
    // (1-v) correction. This identity holds in the full source algebra.
    void large_blocks() {
        if (!streamed)
            return;
        const int length = (p - p / 2) * w;
        space.check(p + 1, std::size_t(length) * (sizeof(T) + 32) + 64,
                    "large block prefix products");
        Rows prefix(p + 1, Row<T>(length));
        prefix[0][0] = 1;
        std::vector<int> known(p + 1);
        std::vector<int> previous;
        Monomial key;
        for (const auto &[code, num] : phi.terms) {
            key.unpack(code, phi.single);
            int k = int(key.bonds.size()), v = int(key.vertices.size());
            if (k <= p / 2)
                continue;
            auto factor = scale(key, num);
            if (!nonzero(factor))
                continue;
            // Reuse only the common vertex prefix. Even there a smaller
            // k can require additional beta coefficients. Extend left to
            // right so every input layer is available before it is read.
            bool common = true;
            for (int i = 0; i < v; ++i) {
                common = common && i < int(previous.size()) && key.vertices[i] == previous[i];
                auto &next = prefix[i + 1];
                int &count = known[i + 1];
                if (!common)
                    count = 0;
                for (; count <= p - k; ++count) {
                    T *out = next.data() + count * w;
                    std::fill_n(out, w, 0);
                    layer(out, prefix[i], m[key.vertices[i]], count);
                }
            }
            previous.swap(key.vertices);
            for (int n = 0; n <= p - k; ++n)
                add(pressure.data() + (k + n) * w, factor.data(), prefix[v].data() + n * w);
        }
    }

    Dressing(const PreparedSpins<Scalar> &model, const Geometry &geo, const SeriesRing<Scalar> &r,
             Space &budget, const Polynomial &phi, const Factorials &fact,
             const VectorLayout<Scalar> *layout, const Settings &cfg)
        : ring(r), space(budget), p(r.order), w(r.width), types(int(geo.steps.size())),
          nm(layout ? int(layout->vertices.size()) : types * (p + 1)), phi(phi), fact(fact),
          axes(layout) {
        const auto bytes = checked_product(r.length, sizeof(T) + 32) + 64;
        space.keep((layout ? 4 : 3) * std::size_t(nm) + 8, bytes, "dressed vertex series");
        pressure = Row<T>(r.length);
        m.resize(nm, Row<T>(r.length));
        a.resize(nm, Row<T>(r.length));
        exponential.resize(nm, Row<T>(r.length));
        space.keep((axes ? axes->factors.size() : geo.edge_types.size()) + p + 1,
                   std::size_t(w) * (sizeof(T) + 32) + 64, "block exchange factors");
        bond_prefix.resize(p + 1, Row<T>(w));
        bond_prefix[0][0] = 1;
        if (axes) {
            vector_sites(model, cfg);
            for (const auto &row : axes->factors) {
                Row<T> f(w);
                for (int j = 0; j < model.channels; ++j)
                    f[j] = T(row[j]);
                factors.push_back(std::move(f));
            }
        } else {
            // Cumulants at zero field from (log cosh x)'' = 1 - tanh(x)^2.
            // The physical field and onsite sources are additional degree-one
            // insertions, with onsite constants entering pressure just once.
            cumulant.assign(p + 1, 0);
            cumulant[2] = 1;
            for (int k = 2; k <= p - 2; k += 2) {
                T choose = 1;
                for (int j = 0; j < k; ++j) {
                    cumulant[k + 2] -= choose * cumulant[j + 1] * cumulant[k - j + 1];
                    choose = choose * (k - j) / (j + 1);
                }
            }
            for (int t = 0; t < types; ++t) {
                int base = t * (p + 1);
                for (int k = 0; k <= p; ++k)
                    m[base + k][0] = cumulant[k];
                exponential[base][0] = 1;
                const auto &s = model.sites[t];
                for (int channel = 0; channel < model.channels; ++channel)
                    for (const auto &[powers, c] : s.terms[channel]) {
                        if (powers[0] == 0)
                            pressure[w + channel] += T(c);
                        else
                            a[base + 1][w + channel] += T(c);
                    }
            }
            for (int link : geo.edge_types) {
                Row<T> f(w);
                auto &b = model.links[link];
                for (int j = 0; j < model.channels; ++j)
                    for (auto &[powers, c] : b.terms[j])
                        f[j] += T(c);
                factors.push_back(std::move(f));
            }
        }
        // Cache small-block products of dressed vertices, including the
        // products with one marked vertex omitted for dPhi/dM.
        std::map<std::vector<int>, int> indices;
        auto index = [&](auto &&self, const std::vector<int> &key, int through) -> int {
            if (key.size() == 1)
                return key.front();
            auto [it, fresh] = indices.try_emplace(key);
            if (!fresh) {
                auto &entry = products[it->second - nm];
                if (entry.through >= through)
                    return it->second;
                entry.through = through;
            }
            int left = self(self, std::vector<int>(key.begin(), key.end() - 1), through);
            if (fresh) {
                space.keep(1, 256 + key.size() * sizeof(int), "vertex products");
                it->second = int(m.size());
                products.push_back({int(m.size()), left, key.back(), through});
                m.emplace_back();
            }
            return it->second;
        };
        Monomial key;
        for (const auto &[code, num] : phi.terms) {
            key.unpack(code, phi.single);
            int k = int(key.bonds.size()), v = int(key.vertices.size());
            if (k > p / 2) {
                ++streamed;
                continue;
            }
            space.keep(1, 160 + v * 32 + w * (sizeof(T) + 32), "block terms");
            auto factor = scale(key, num);
            if (!nonzero(factor))
                continue;
            Term term{k, v, index(index, key.vertices, p - k), std::move(factor), {}};
            for (int i = 0; i < v;) {
                int j = i + 1;
                while (j < v && key.vertices[j] == key.vertices[i])
                    ++j;
                auto rest = key.vertices;
                rest.erase(rest.begin() + i);
                term.derivatives.push_back({key.vertices[i], index(index, rest, p - k), j - i});
                i = j;
            }
            terms.push_back(std::move(term));
        }
        // A product entering via k exchange lines is used only through
        // p-k. Wait for all uses before allocating this shared prefix.
        for (const auto &product : products) {
            auto len = std::size_t(product.through + 1) * w;
            space.keep(len, sizeof(T) + 32, "vertex product coefficients");
            m[product.dest].resize(len);
        }
    }

    Row<Scalar> solve() {
        for (int n = 1; n <= p; ++n) {
            // M is available through n-1. A block with k lines advances
            // the known M products at n-1 to order n-1+k in Phi and A.
            for (auto &z : products)
                if (n - 1 <= z.through) {
                    T *value = m[z.dest].data() + (n - 1) * w;
                    layer(value, m[z.left], m[z.right], n - 1);
                }
            for (auto &term : terms) {
                if (n - 1 + term.order > p)
                    continue;
                const int d = (n - 1 + term.order) * w, s = (n - 1) * w;
                // Block-cut tree identity: one copy per vertex, then
                // 1 - v copies per block. This counts every diagram once.
                add(pressure.data() + d, term.scale.data(), m[term.value].data() + s,
                    1 - term.vertices);
                for (auto [at, rest, count] : term.derivatives)
                    add(a[at].data() + d, term.scale.data(), m[rest].data() + s, count);
            }
            if (axes) {
                dress_vectors(n);
                continue;
            }
            for (int t = 0; t < types; ++t) {
                int base = t * (p + 1), d = n * w;
                // E(z) = exp(sum A_j z^j), hence q E_q=sum j A_j E_(q-j).
                // A_j starts at beta^j. All the E factors on the right
                // are from previous beta layers.
                for (int q = 1; q <= n; ++q) {
                    T *eq = exponential[base + q].data() + d;
                    for (int k = 1; k <= q; ++k)
                        layer(eq, a[base + k], exponential[base + q - k], n, k);
                    for (int j = 0; j < w; ++j)
                        eq[j] /= q;
                }
                for (int k = 0; k <= p - n; ++k) {
                    T *mk = m[base + k].data() + d;
                    for (int q = 1; q <= n; ++q)
                        if (cumulant[k + q] != 0)
                            for (int j = 0; j < w; ++j)
                                mk[j] += cumulant[k + q] * exponential[base + q][d + j];
                }
                for (int j = 0; j < w; ++j)
                    pressure[d + j] += m[base][d + j];
            }
        }
        large_blocks();
        if constexpr (std::is_same_v<Scalar, T>)
            return std::move(pressure);
        else {
            Row<Scalar> out;
            out.reserve(pressure.size());
            for (auto &value : pressure)
                out.push_back(value.template convert_to<Scalar>());
            return out;
        }
    }
};
} // namespace glc::classical::blocks
