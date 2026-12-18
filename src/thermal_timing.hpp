#pragma once
#include "glc/timing.hpp"

namespace glc::thermal_detail {
// Each worker has a private row. Timings are elapsed intervals, including
// scheduling delays. Only the caller measures the batch wall clock.
struct alignas(64) Work {
    double multiplicity = 0, selection = 0, graph = 0;
    double analytic = 0, assembly = 0, trace = 0, subtraction = 0, cleanup = 0;
};

class WorkTimer {
    Work *out_;
    double Work::*field_;
    Clock::time_point start_;

  public:
    WorkTimer(Work *out, double Work::*field) : out_(out), field_(field) {
        if (out_)
            start_ = Clock::now();
    }
    void next(double Work::*field) {
        if (out_) {
            const auto now = Clock::now();
            out_->*field_ += std::chrono::duration<double>(now - start_).count();
            start_ = now;
            field_ = field;
        }
    }
    ~WorkTimer() {
        if (out_)
            out_->*field_ += seconds_since(start_);
    }
};
} // namespace glc::thermal_detail
