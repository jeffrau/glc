#pragma once
#include "glc/pairs.hpp"
#include "spin_graph.hpp"
#include <list>
#include <optional>

namespace glc::pair_detail {
// One active graph can occur in many embeddings. Cache its exterior
// problems together and evict whole graphs in least-recently-used order.
// Only the ordered reduction thread accesses this cache.
class IsingBoundaryCache {
  public:
    struct Signature {
        Real offset = 0; // also fixes the scale used by the resonance screen
        // Canonical active vertex, directed reference colour, exterior level.
        std::vector<std::array<int, 3>> links;
        auto operator<=>(const Signature &) const = default;
    };

  private:
    struct Record {
        spin_graph::Layout layout;
        FinitePair value;
    };
    using History = std::list<const GraphKey *>;
    struct Bucket {
        History::iterator position;
        std::size_t bytes = 0;
        // Different retained projectors. Grade two only needs the vacuum.
        std::map<Signature, Record> single;
        std::map<Signature, Series> pair;
    };
    std::map<GraphKey, Bucket> cache;
    History recent;
    Bucket *current = nullptr;
    std::size_t used = 0, budget;
    PairInteraction &stats;

    bool admit(std::size_t cost) {
        if (cost > budget - (current ? current->bytes : 0))
            return false;
        while (cost > budget - used) {
            auto old = cache.find(*recent.back());
            recent.pop_back();
            used -= old->second.bytes;
            cache.erase(old);
        }
        used += cost;
        stats.frozen_cache_bytes = std::max(stats.frozen_cache_bytes, used);
        return true;
    }

  public:
    IsingBoundaryCache(std::size_t budget, PairInteraction &stats) : budget(budget), stats(stats) {}

    // The history and buckets point into each other.
    IsingBoundaryCache(const IsingBoundaryCache &) = delete;
    IsingBoundaryCache &operator=(const IsingBoundaryCache &) = delete;

    bool select(GraphKey key) {
        current = nullptr;
        if (auto it = cache.find(key); it != cache.end()) {
            current = &it->second;
            recent.splice(recent.begin(), recent, current->position);
        } else {
            const auto bytes = 256 + sizeof(Bucket) + sizeof(GraphKey) + sizeof(int) * key.capacity();
            if (!admit(bytes))
                return false;
            auto entry = cache.try_emplace(std::move(key)).first;
            recent.push_front(&entry->first);
            current = &entry->second;
            current->position = recent.begin();
            current->bytes = bytes;
        }
        return true;
    }

    std::optional<FinitePair> find(const Signature &sig, bool pair,
                                   const spin_graph::Layout &layout) {
        if (pair) {
            if (auto it = current->pair.find(sig); it != current->pair.end()) {
                ++stats.two_frozen_hits;
                FinitePair block;
                block.vacuum = it->second;
                return block;
            }
        } else if (auto it = current->single.find(sig); it != current->single.end()) {
            ++stats.one_frozen_hits;
            const auto &item = it->second;
            return spin_graph::restore(item.value, item.layout, layout);
        }
        return {};
    }

    void save(Signature sig, bool pair, const spin_graph::Layout &layout, const FinitePair &value) {
        const auto sites = layout.rows.size();
        std::size_t bytes = 192 + sizeof(Signature) + sizeof(Series) +
                            sig.links.capacity() * sizeof(sig.links.front()) +
                            value.vacuum.c.size() * sizeof(Real);
        if (!pair)
            bytes += sizeof(Record) + sites * sizeof(int) + value.hopping.size() *
                         (sizeof(Matrix) + 64 + sizeof(Complex) * sites * sites);
        if (!admit(bytes))
            return;
        if (pair)
            current->pair.emplace(std::move(sig), value.vacuum);
        else
            current->single.emplace(std::move(sig), Record{layout, value});
        current->bytes += bytes;
        ++stats.frozen_cache_entries;
    }
};
} // namespace glc::pair_detail
