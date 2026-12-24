#include "abstract_sites.hpp"
#include "compensated_sum.hpp"
#include "exact_zero.hpp"
#include "thermal_response.hpp"
#include "thermal_sum.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>

namespace glc::thermal_detail {
namespace {
// Events are terms in -H + sum h_i Q_i. A bond has one common index
// joining two lists of one-spin matrices. Exchange needs at most three
// entries per list. Bond probes can have larger rank. An onsite event
// has one letter. Keeping -J in the right leg preserves orientation.
// Two extra letters for the probes. A connected set of edges can
// span one more vertex than there are events. Four bits per occurrence
// suffice in the per-vertex cyclic signature.
constexpr int capacity = Products::max_order + 3;
static_assert(capacity <= 15);
using Word = std::array<int, capacity>;
struct Event {
    int a, b, left, right, source;
};
struct Average {
    Complex moment{}, connected{};
};
class LocalProducts {
    const Batch &batch;
    const int vertices, order;
    const std::size_t budget;
    Products result;
    std::vector<Event> events;
    std::vector<std::vector<Matrix>> letters;
    std::map<Word, std::vector<Complex>> tensors;
    std::map<Word, Average> averages;
    std::vector<Series> corrections;
    Word ids{}, degrees{};
    int bonds = 0, end_terms = 0;
    int markers = 0, frequency = 0;
    bool ordered = false, bond_sources = false;
    Word minimum{};
    std::vector<Complex> *values = nullptr;
    std::array<Complex, capacity> residual{};
    std::size_t cache_entries = 0, used = 0, tensor_bytes = 0;

    void charge(std::size_t bytes) {
        if (bytes > budget - used)
            throw std::length_error("thermal products exceed max_local_workspace_bytes");
        used += bytes;
        result.weight.workspace = std::max(result.weight.workspace, used);
    }

    // Share exactly identical local factors across directions and translations.
    // No comparison tolerance is used for coupling ratios or small fields.
    int alphabet(std::vector<Matrix> ops) {
        for (int i = 0; i < int(letters.size()); ++i)
            if (letters[i].size() == ops.size() && letters[i][0].rows() == ops[0].rows() &&
                letters[i] == ops)
                return i;
        letters.push_back(std::move(ops));
        return int(letters.size()) - 1;
    }

    // Tensor axes correspond to incident events in time order. Contract
    // only the one-spin Hilbert space here, normalizing at each vertex.
    const Complex *tensor(const Word &key, int length) {
        if (auto it = tensors.find(key); it != tensors.end())
            return it->second.data();
        std::size_t size = 1;
        for (int i = 0; i < length; ++i) {
            auto rank = letters[key[i] - 1].size();
            if (size > std::numeric_limits<int>::max() / rank)
                throw std::length_error("thermal products local trace tensor exceeds index range");
            size *= rank;
        }
        charge(192 + size * sizeof(Complex));
        tensor_bytes += 192 + size * sizeof(Complex);
        auto &values = tensors[key];
        values.reserve(size);
        auto next = [&](auto &&self, int i, const Matrix &a) -> void {
            for (const auto &b : letters[key[i] - 1]) {
                if (i + 1 == length)
                    values.push_back(a.cwiseProduct(b.transpose()).sum() / Real(a.rows()));
                else
                    self(self, i + 1, a * b);
            }
        };
        for (auto &a : letters[key[0] - 1]) {
            if (length == 1)
                values.push_back(a.trace() / Real(a.rows()));
            else
                next(next, 1, a);
        }
        return values.data();
    }

    // Sum the common Cartesian indices. A vertex pays its trace on
    // closing its last leg, so a zero entry skips the remaining suffix.
    Complex contract(const Word &sequence, int n) {
        // Bound reuse of large trace tables. Pointers into the cache
        // are live only within one contraction.
        if (tensor_bytes > std::min<std::size_t>(256u << 20, budget / 2)) {
            tensors.clear();
            used -= tensor_bytes;
            tensor_bytes = 0;
        }
        Word keys[capacity]{}, position[capacity]{};
        Word lengths{}, last{}, digits{}, left_stride{}, right_stride{};
        const Complex *table[capacity]{};
        for (int i = 0; i < n; ++i) {
            auto &e = events[sequence[i]];
            position[e.a][lengths[e.a]] = i;
            keys[e.a][lengths[e.a]++] = e.left + 1;
            last[e.a] = i;
            if (e.b >= 0) {
                position[e.b][lengths[e.b]] = i;
                keys[e.b][lengths[e.b]++] = e.right + 1;
                last[e.b] = i;
            }
        }
        // Cyclic rotations of a local word share the same trace tensor.
        // Rotate its axes and strides together, keeping the shared index
        // of each interaction attached to the same two occurrences.
        for (int v = 0; v < vertices; ++v) {
            int d = lengths[v];
            if (!d)
                continue;
            auto &key = keys[v];
            int first = 0;
            for (int i = 1; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    auto a = key[(i + j) % d], b = key[(first + j) % d];
                    if (a < b)
                        first = i;
                    if (a != b)
                        break;
                }
            }
            std::rotate(key.begin(), key.begin() + first, key.begin() + d);
            table[v] = tensor(key, d);
            int stride = 1;
            for (int j = d - 1; j >= 0; --j) {
                int i = position[v][(j + first) % d];
                (events[sequence[i]].a == v ? left_stride : right_stride)[i] = stride;
                stride *= letters[key[j] - 1].size();
            }
        }
        auto visit = [&](auto &&self, int i) -> Complex {
            if (i == n)
                return 1;
            const auto &e = events[sequence[i]];
            int a = e.a, b = e.b, rank = int(letters[e.left].size());
            int x = digits[a], y = b < 0 ? 0 : digits[b];
            Complex sum{};
            for (int k = 0; k < rank; ++k) {
                digits[a] = x + k * left_stride[i];
                if (b >= 0)
                    digits[b] = y + k * right_stride[i];
                Complex value = last[a] == i ? table[a][digits[a]] : Complex{1};
                if (b >= 0 && last[b] == i)
                    value *= table[b][digits[b]];
                if (value != Complex{})
                    sum += value * self(self, i + 1);
            }
            digits[a] = x;
            if (b >= 0)
                digits[b] = y;
            return sum;
        };
        return visit(visit, 0);
    }

    // Disjoint events commute. Each vertex sees a cyclic order of
    // incident occurrences, with the SAME occurrence number at both
    // ends of a bond. Keeping both is important for repeated bonds.
    // A pure exchange triple reduces further to a permutation sign,
    // since tr(S_a S_b S_c) is proportional to i epsilon_abc for any S.
    using Cycles = std::array<std::uint64_t, capacity>;
    struct Entry {
        Word sequence;
        std::int64_t multiplicity, sign;
    };
    Complex symmetrized(const Word &word, int n, const Word &degree, bool pair) {
        Word sequence{}, types{};
        int fixed = 0, group = 0;
        Word triple{};
        for (int v = 0; v < vertices; ++v)
            triple[v] = degree[v] == 3;
        // At degree two Tr(AB)=Tr(BA). Such vertices never constrain
        // the time order. Fix one active event by global cyclicity.
        for (int i = 0; i < n; ++i) {
            auto &e = events[word[i] - 1];
            if (e.b < 0 || e.source >= 0) {
                triple[e.a] = false;
                if (e.b >= 0)
                    triple[e.b] = false;
            }
            if (degree[e.a] <= 2 && (e.b < 0 || degree[e.b] <= 2)) {
                if (pair && i < 2) {
                    if (frequency)
                        return {}; // the split is immaterial across this marker
                } else
                    sequence[fixed++] = word[i] - 1;
            }
        }
        int length = fixed;
        for (int i = 0; i < n; ++i) {
            const auto &e = events[word[i] - 1];
            if ((pair && i < 2) || degree[e.a] > 2 || (e.b >= 0 && degree[e.b] > 2)) {
                if (!i || word[i] != word[i - 1])
                    group = i;
                types[length++] = group;
            }
        }
        int start = pair ? fixed + 2 : std::min(n, fixed + 1);
        // With P=-H the split after r letters in A P^r B P^(L-r)
        // has weight (-1)^r binomial(k,r) in ad_H^k B. Any term
        // invisible to the local time orders can only be thermal:
        // its two commutator placements cancel. Choose k of the L
        // active occurrences in order. The multiset factorials are
        // already included by grow() and onsite().
        if (pair && n - start < frequency)
            return {};
        Real factor = 1;
        if (pair)
            for (int i = 0; i < frequency; ++i)
                factor *= n - start - i;
        Complex sum{}, error{};
        std::size_t count = 0;
        std::map<Cycles, Entry> grouped;
        // Equal IDs have equal multiplicities in the labelled ordering
        // sum. Permute type numbers, then index copies as encountered.
        auto add_order = [&](int split, std::int64_t coefficient) {
            Cycles cycles{};
            Word seen{};
            for (int i = fixed; i < n; ++i) {
                int j = i;
                if (pair && i > fixed && i <= fixed + 1 + split)
                    j = i == fixed + 1 + split ? fixed + 1 : i + 1;
                int k = types[j] + seen[types[j]]++;
                auto &e = events[word[k] - 1];
                sequence[i] = word[k] - 1;
                cycles[e.a] = (cycles[e.a] << 4) | k;
                if (e.b >= 0)
                    cycles[e.b] = (cycles[e.b] << 4) | k;
            }
            int sign = 1;
            for (int v = 0; v < vertices; ++v) {
                auto &c = cycles[v];
                if (degree[v] <= 2) {
                    c = 0;
                    continue;
                }
                auto best = c;
                int shift = 4 * (degree[v] - 1);
                for (int j = 1; j < degree[v]; ++j) {
                    c = (c >> 4) | ((c & 15) << shift);
                    best = std::min(best, c);
                }
                c = best;
                if (triple[v]) {
                    if ((c & 15) < ((c >> 4) & 15))
                        sign = -sign;
                    c = 0;
                }
            }
            auto [it, added] = grouped.try_emplace(cycles, Entry{sequence, 0, sign});
            it->second.multiplicity += coefficient * sign;
            if (added && grouped.size() > cache_entries) {
                charge(320);
                ++cache_entries;
            }
        };
        do {
            std::int64_t weight = 1;
            for (int r = 0; r <= (pair ? frequency : 0); ++r) {
                add_order(r, weight);
                weight = -weight * (frequency - r) / (r + 1);
            }
            ++count;
        } while (std::next_permutation(types.begin() + start, types.begin() + n));
        for (auto &[key, entry] : grouped) {
            if (!entry.multiplicity)
                continue;
            // Each representative includes the sign of its own exchange triples.
            // Only a fully symmetrized trace is real by reversal.
            auto z = contract(entry.sequence, n);
            detail::add_compensated(
                sum, error, Real(entry.sign * entry.multiplicity) * (pair ? z : Complex(z.real())));
            ++result.orderings;
        }
        return (sum + error) * (factor / Real(count));
    }

    // Joint cumulants of the symmetrized infinite-temperature moments.
    // Each partition has exactly one block containing the first labelled
    // occurrence. Subsets of identical events share a value but keep their
    // multiplicities. Disjoint components factor before any trace work.
    Average average(const Word &word, int n) {
        if (auto it = averages.find(word); it != averages.end())
            return it->second;
        if (n < 2)
            return {};
        const bool pair =
            ordered && events[word[0] - 1].source >= 0 && events[word[1] - 1].source >= 0;
        if (pair && n - 2 < frequency)
            return {};
        Word degree{}, partial{};
        std::array<unsigned, capacity> adjacent{};
        unsigned support = 0;
        for (int i = 0; i < n; ++i) {
            auto &e = events[word[i] - 1];
            ++degree[e.a];
            support |= 1u << e.a;
            if (e.b >= 0) {
                ++degree[e.b];
                support |= 1u << e.b;
                if (e.source >= 0)
                    partial[e.a] = partial[e.b] = 1;
                adjacent[e.a] |= 1u << e.b;
                adjacent[e.b] |= 1u << e.a;
            }
        }
        // Onsite letters are centred. Each exchange leg is traceless.
        for (int v = 0; v < vertices; ++v)
            if (degree[v] == 1 && !partial[v])
                return {};
        unsigned part = support & -support;
        for (unsigned queue = part; queue;) {
            unsigned added = adjacent[std::countr_zero(queue)] & ~part;
            queue = (queue & (queue - 1)) | added;
            part |= added;
        }
        Average value;
        if (part != support) {
            Word a{}, b{};
            int l = 0, r = 0;
            for (int i = 0; i < n; ++i)
                if (part >> events[word[i] - 1].a & 1)
                    a[l++] = word[i];
                else
                    b[r++] = word[i];
            // In separate components a positive commutator has zero mean.
            if (!pair || !frequency ||
                !(((part >> events[word[0] - 1].a) ^ (part >> events[word[1] - 1].a)) & 1))
                value.moment = average(a, l).moment * average(b, r).moment;
        } else {
            value.moment = symmetrized(word, n, degree, pair);
            Complex sum = value.moment, error{};
            for (unsigned mask = 3; mask < (1u << n) - 1; mask += 2) {
                // For k>0 the marked pair stays together. The other
                // blocks give precisely the partition-function division.
                if (pair && frequency && !(mask & 2))
                    continue;
                int count = std::popcount(mask);
                if (count > n - 2)
                    continue;
                Word a{}, b{};
                int l = 0, r = 0;
                for (int i = 0; i < n; ++i)
                    if (mask >> i & 1)
                        a[l++] = word[i];
                    else
                        b[r++] = word[i];
                auto first = average(a, l).connected;
                if (first != Complex{})
                    detail::add_compensated(sum, error, -first * average(b, r).moment);
            }
            value.connected = sum + error;
        }
        charge(224);
        averages.emplace(word, value);
        return value;
    }

    void collect(int n, Real factor, int source, int power, int row) {
        if (values) {
            int k = n - markers - (markers == 2 ? frequency : 0);
            if (k >= 0 && k < int(values->size()))
                detail::add_compensated((*values)[k], residual[k],
                                        factor * average(ids, n).connected);
            return;
        }
        ++result.multisets;
        auto &w = result.weight;
        // With a two-source response the rows are derivatives. A higher
        // field series uses Taylor coefficients until finish_responses.
        if (batch.field_order == 2 && power == 2 && batch.pair(source, source) == std::size_t(row))
            factor *= 2;
        auto &out = row < 0 ? w.log_z : w.derivatives[row];
        detail::add_compensated(out.c[n], corrections[row + 1].c[n],
                                factor * average(ids, n).connected.real());
    }

    bool add_source(int channel, int &source, int &degree, int &index) const {
        if (degree == int(batch.field_order))
            return false;
        if (!degree)
            source = index = channel;
        else if (batch.field_order == 2) {
            auto pair = batch.pair(source, channel);
            if (!pair)
                return false;
            index = int(*pair);
        } else
            index = degree;
        ++degree;
        return true;
    }

    // Use all sites, require a connected exchange support, and let each
    // exchange or onsite term occur repeatedly. An event with count m
    // contributes 1/m! after converting labelled moments to Taylor powers.
    void onsite(int start, int n, Real factor, int first, int power, int row) {
        int missing = 0, earliest = vertices;
        for (int v = 0; v < vertices; ++v)
            if (degrees[v] < minimum[v]) {
                missing += minimum[v] - degrees[v];
                earliest = std::min(earliest, v);
            }
        if (missing > order - n)
            return;
        if (!missing)
            collect(n, factor, first, power, row);
        if (n == order)
            return;
        for (int id = start; id < end_terms; ++id) {
            auto &e = events[id];
            if (e.a > earliest)
                break;
            int source = first, degree = power, index = row;
            Real scale = factor;
            int r = 0;
            for (; r < order - n;) {
                if (e.source >= 0 && !add_source(e.source, source, degree, index))
                    break;
                ids[n + r] = id + 1;
                ++degrees[e.a];
                scale /= ++r;
                onsite(id + 1, n + r, scale, source, degree, index);
            }
            degrees[e.a] -= r;
            std::fill_n(ids.begin() + n, r, 0);
        }
    }

    void grow(int start, int n, Real factor, Word component, int parts) {
        int source = -1, degree = 0, index = -1;
        if (bond_sources)
            for (int i = 0; i < n; ++i) {
                auto channel = events[ids[i] - 1].source;
                if (channel < 0)
                    continue;
                if (!add_source(channel, source, degree, index))
                    return;
            }
        if (parts == 1)
            onsite(bonds, n, factor, source, degree, index);
        if (parts - 1 > order - n || n == order || parts - 1 > bonds - start)
            return;
        int missing = 0;
        for (int v = 0; v < vertices; ++v)
            missing += std::max(0, minimum[v] - degrees[v]);
        if (missing > 2 * (order - n))
            return;
        for (int id = start; id < bonds; ++id) {
            auto &e = events[id];
            Word merged = component;
            int a = component[e.a], b = component[e.b];
            std::replace(merged.begin(), merged.begin() + vertices, a, b);
            int left = parts - (a != b);
            if (left - 1 > bonds - id - 1)
                continue;
            Real scale = factor;
            int r = 0;
            while (n + r < order - left + 1) {
                ids[n + r] = id + 1;
                ++degrees[e.a];
                ++degrees[e.b];
                scale /= ++r;
                grow(id + 1, n + r, scale, merged, left);
            }
            degrees[e.a] -= r;
            degrees[e.b] -= r;
            std::fill_n(ids.begin() + n, r, 0);
        }
    }

  public:
    LocalProducts(const Batch &b, int v, int n, const Limits &limits)
        : batch(b), vertices(v), order(n), budget(limits.dense_bytes_per_worker()) {
        charge(32768 + (batch.count() + 1) * (2 * sizeof(Series) + 2 * (order + 1) * sizeof(Real)));
        result.weight.log_z = Series(order);
        result.weight.derivatives.assign(batch.count(), Series(order));
        corrections.assign(batch.count() + 1, Series(order));
    }

    void prepare(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites) {
        std::map<int, std::pair<int, int>> pair_letters;
        for (auto &instance : cluster) {
            auto &t = p.terms[instance.term];
            if (t.model_bond < 0)
                continue;
            const auto &j = p.model->bonds[t.model_bond].exchange;
            if (j.isZero(0))
                continue;
            auto vertex = [&](Site s) {
                s.cell = s.cell + instance.origin;
                return int(std::find(sites.begin(), sites.end(), s) - sites.begin());
            };
            int a = vertex(t.sites[0]), b = vertex(t.sites[1]);
            if (a >= vertices || b >= vertices || a == b)
                throw std::logic_error("invalid thermal product edge");
            auto &x = p.spins[sites[a].basis];
            auto &y = p.spins[sites[b].basis];
            auto [it, new_pair] = pair_letters.try_emplace(t.model_bond);
            if (new_pair) {
                charge(1024 + 3 * sizeof(Complex) * (x[0].size() + y[0].size()));
                std::vector<Matrix> left, right;
                for (int u = 0; u < 3; ++u)
                    if (!j.row(u).isZero(0)) {
                        left.push_back(x[u]);
                        right.push_back(-(j(u, 0) * y[0] + j(u, 1) * y[1] + j(u, 2) * y[2]));
                    }
                it->second.first = alphabet(std::move(left));
                it->second.second = alphabet(std::move(right));
            }
            charge(128);
            events.push_back({a, b, it->second.first, it->second.second, -1});
        }
        minimum.fill(2);
        if (!markers)
            for (const auto &instance : cluster) {
                auto &t = p.terms[instance.term];
                if (t.model_bond < 0)
                    continue;
                for (auto &[channel, q] : batch.sources[instance.term]) {
                    auto vertex = [&](Site v) {
                        v.cell = v.cell + instance.origin;
                        return int(std::find(sites.begin(), sites.end(), v) - sites.begin());
                    };
                    const int a = vertex(t.sites[0]), b = vertex(t.sites[1]);
                    const int da = p.model->atoms[sites[a].basis].twice_spin + 1;
                    charge(256 + sizeof(Complex) * q.size());
                    Matrix centered = q;
                    Real offset = q.trace().real() / q.rows();
                    centered.diagonal().array() -= offset;
                    if (vertices == 2)
                        result.weight.derivatives[channel].c[1] += offset;
                    if (exact_zero(centered))
                        continue;
                    probe({a, b, &centered}, da, int(q.rows()) / da);
                    events.back().source = int(channel);
                    // A general bond can have nonzero partial traces.
                    minimum[a] = minimum[b] = 1;
                    bond_sources = true;
                }
            }
        bonds = int(events.size());
        int maxdim = 1;
        for (int v = 0; v < vertices; ++v) {
            int a = sites[v].basis;
            int d = p.model->atoms[a].twice_spin + 1;
            maxdim = std::max(maxdim, d);
            // An identity term contributes only to the first cumulant
            // on a singleton. Remove it before forming higher products.
            auto append = [&](const Matrix &q, int channel) {
                charge(512 + sizeof(Complex) * d * d);
                Real center = q.trace().real() / d;
                if (vertices == 1 && !markers)
                    (channel < 0 ? result.weight.log_z : result.weight.derivatives[channel]).c[1] +=
                        center;
                Matrix op = q;
                op.diagonal().array() -= center;
                if (exact_zero(op))
                    return;
                events.push_back({v, -1, alphabet({std::move(op)}), -1, channel});
            };
            for (auto &instance : cluster) {
                auto &t = p.terms[instance.term];
                if (t.model_bond < 0 && t.sites.size() == 1 && t.sites.front().basis == a &&
                    instance.origin == sites[v].cell) {
                    append(-t.h, -1);
                    for (auto &[channel, q] : batch.sources[instance.term])
                        append(q, int(channel));
                }
            }
        }
        charge((order + 2) * sizeof(Complex) * maxdim * maxdim);
        end_terms = int(events.size());
    }

    // A general directed two-site measurement need not be bilinear
    // or have vanishing partial traces. Expand in exact matrix units
    // on the smaller space. The first endpoint is the fast index.
    void probe(const ProductMark &m, int da, int db) {
        const auto &q = *m.matrix;
        if (m.a == m.b) {
            charge(512 + sizeof(Complex) * q.size());
            events.push_back({m.a, -1, alphabet({q}), -1, 0});
            return;
        }
        std::vector<Matrix> left, right;
        bool swap = da > db;
        int d = std::min(da, db), l = std::max(da, db);
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                Matrix op(l, l);
                for (int a = 0; a < l; ++a)
                    for (int b = 0; b < l; ++b)
                        op(a, b) = swap ? q(a + da * i, b + da * j) : q(i + da * a, j + da * b);
                if (exact_zero(op))
                    continue;
                charge(256 + sizeof(Complex) * (d * d + l * l));
                (swap ? right : left).push_back(Matrix::Zero(d, d));
                (swap ? right : left).back()(i, j) = 1;
                (swap ? left : right).push_back(std::move(op));
            }
        events.push_back({m.a, m.b, alphabet(std::move(left)), alphabet(std::move(right)), 0});
    }

    std::size_t spatial(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites,
                        const std::vector<ProductMark> &marks, int n, int k, bool kubo,
                        ProductRows &means, ProductRows &pairs) {
        markers = 2;
        frequency = k;
        ordered = !kubo;
        prepare(p, cluster, sites);
        // With fixed probes a beta^r moment contains r+k Hamiltonians.
        // Marker terms have zero Hamiltonian. Only the diagonal pair is real.
        Real unit = 1;
        for (const auto &instance : cluster)
            unit = std::max(unit, p.terms[instance.term].h.cwiseAbs().maxCoeff());
        std::array<Real, capacity> scale;
        scale[0] = 1;
        for (int r = 1; r <= n + k; ++r)
            scale[r] = scale[r - 1] * unit;
        const auto size = marks.size();
        const auto bytes = sizeof(std::vector<Complex>) + (n + 1) * sizeof(Complex);
        if (size && size + 1 > budget / bytes / size)
            throw std::length_error("thermal products exceed max_local_workspace_bytes");
        charge(bytes * (size + 1) * size);
        means.assign(size, std::vector<Complex>(n + 1));
        pairs.assign(size * size, std::vector<Complex>(n + 1));
        for (auto &m : marks)
            probe(m, p.model->atoms[sites[m.a].basis].twice_spin + 1,
                  p.model->atoms[sites[m.b].basis].twice_spin + 1);

        // Markers are fixed labelled occurrences, even for coincident
        // identical probes. A marked edge connects its two vertices
        // without consuming an order of H.
        auto solve = [&](int i, int j, std::vector<Complex> &row) {
            markers = j < 0 ? 1 : 2;
            values = &row;
            residual.fill({});
            minimum.fill(2);
            degrees.fill(0);
            ids.fill(0);
            Word component{};
            for (int v = 0; v < vertices; ++v)
                component[v] = v;
            int parts = vertices;
            for (int t = 0; t < markers; ++t) {
                int id = end_terms + (t ? j : i);
                ids[t] = id + 1;
                auto &e = events[id];
                ++degrees[e.a];
                if (e.b >= 0) {
                    ++degrees[e.b];
                    minimum[e.a] = minimum[e.b] = 1;
                    int a = component[e.a], b = component[e.b];
                    std::replace(component.begin(), component.begin() + vertices, a, b);
                    parts -= a != b;
                }
            }
            if (frequency)
                for (int t = 0; t < markers; ++t) {
                    auto &e = events[ids[t] - 1];
                    if (e.b < 0)
                        minimum[e.a] = 3;
                }
            grow(0, markers, 1, component, parts);
            for (int r = 0; r <= n; ++r)
                row[r] += residual[r];
            topology::largest(row);
        };
        for (std::size_t i = 0; i < size; ++i) {
            if (!frequency)
                solve(int(i), -1, means[i]);
            for (std::size_t j = i; j < size; ++j) {
                auto &row = pairs[i * size + j];
                solve(int(i), int(j), row);
                for (int r = 0; r <= n; ++r)
                    if (i == j)
                        row[r] = real_trace(row[r], scale[r + k] - 1,
                                            "thermal product autocorrelation");
                    else
                        pairs[j * size + i][r] = std::conj(row[r]);
            }
        }
        return result.weight.workspace;
    }

    Products run(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites) {
        prepare(p, cluster, sites);
        Word component{};
        for (int i = 0; i < vertices; ++i)
            component[i] = i;
        grow(0, 0, 1, component, vertices);
        for (int i = 0; i < int(corrections.size()); ++i) {
            auto &s = i ? result.weight.derivatives[i - 1] : result.weight.log_z;
            for (int k = 0; k <= order; ++k)
                s.c[k] += corrections[i].c[k];
            topology::largest(s.c);
        }
        return std::move(result);
    }
};
} // namespace

Products product_weight(const Prepared &p, const Batch &batch, const Cluster &cluster,
                        const std::vector<Site> &sites, std::size_t order, const Limits &limits) {
    if (order > Products::max_order || sites.size() > order + 1)
        throw std::logic_error("invalid thermal product support");
    return LocalProducts(batch, int(sites.size()), int(order), limits).run(p, cluster, sites);
}
std::size_t product_pairs(const Prepared &p, const Cluster &cluster, const std::vector<Site> &sites,
                          const std::vector<ProductMark> &marks, int order, int power, bool kubo,
                          const Limits &limits, ProductRows &means, ProductRows &pairs) {
    if (order + power > Products::max_order || sites.size() > capacity)
        throw std::logic_error("invalid thermal product measurement support");
    Batch batch;
    batch.sources.resize(p.terms.size());
    return LocalProducts(batch, int(sites.size()), order + power + 2, limits)
        .spatial(p, cluster, sites, marks, order, power, kubo, means, pairs);
}
} // namespace glc::thermal_detail
