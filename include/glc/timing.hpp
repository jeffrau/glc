#pragma once
#include <chrono>
#include <map>
#include <string>
namespace glc {
using Clock = std::chrono::steady_clock;
inline double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
class ScopedTiming {
    std::map<std::string, double> &totals_;
    const char *phase_;
    Clock::time_point start_ = Clock::now();
    bool active_ = true;

  public:
    ScopedTiming(std::map<std::string, double> &totals, const char *phase)
        : totals_(totals), phase_(phase) {}
    void stop() {
        if (active_) {
            totals_[phase_] += seconds_since(start_);
            active_ = false;
        }
    }
    ~ScopedTiming() {
        stop();
    }
};
} // namespace glc
