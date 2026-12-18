#pragma once
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>
namespace glc::local_detail {
// Check dimensions before constructing Eigen matrices or multiplying sizes.
// The estimate covers dense buffers only, excluding sparse assembly and caches.
inline std::size_t square_workspace(std::size_t dimension, std::size_t bytes_per_element,
                                    std::size_t budget, const char *kernel) {
    if (dimension && bytes_per_element > budget / dimension / dimension)
        throw std::length_error(std::string(kernel) +
                                " dense workspace exceeds max_local_workspace_bytes per worker");
    return dimension * dimension * bytes_per_element;
}

// Bound simultaneous allocations of the estimated dense kernel workspace.
// Sparse operators, cluster inventories and saved linked weights are separate.
class Workspace {
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t limit, used = 0, high = 0;

  public:
    explicit Workspace(std::size_t bytes) : limit(bytes) {}
    std::size_t peak() const {
        return high;
    } // after joining all workers
    class Lease {
        Workspace &pool;
        std::size_t size;

      public:
        Lease(Workspace &p, std::size_t bytes) : pool(p), size(bytes) {
            if (size > pool.limit)
                throw std::length_error("dense workspace exceeds max_local_workspace_bytes");
            std::unique_lock lock(pool.mutex);
            pool.changed.wait(lock, [&] { return size <= pool.limit - pool.used; });
            pool.used += size;
            pool.high = std::max(pool.high, pool.used);
        }
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease() {
            {
                std::lock_guard lock(pool.mutex);
                pool.used -= size;
            }
            pool.changed.notify_all();
        }
    };
};
} // namespace glc::local_detail
