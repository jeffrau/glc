#include "ground_orders.hpp"
#include "local_space.hpp"
#include <type_traits>

namespace glc::local_detail {
namespace {
// Products of two purely imaginary factors can still be real. An
// inconclusive test uses complex arithmetic, even for a tiny component.
bool real_product(const Factor &f, bool pair) {
    int phase = 0;
    auto pure = [&](const Matrix &m) {
        if ((m.imag().array() == 0).all())
            return true;
        ++phase;
        return (m.real().array() == 0).all();
    };
    if (f.c.imag() != 0) {
        if (f.c.real() != 0)
            return false;
        ++phase;
    }
    return pure(f.left) && (!pair || pure(f.right)) && phase % 2 == 0;
}

struct Plan {
    bool real = true;
    std::size_t line = 0, bytes = 0;
    explicit Plan(const Space &s) {
        if (!s.vacuum)
            throw std::logic_error("missing vacuum energy cut");
        const auto &cut = *s.vacuum;
        // One term can change at most the digits on its endpoints.
        for (const auto &op : cut.reverse.ops) {
            line = std::min(s.size(), line + std::size_t(op.d) * (op.b < 0 ? 1 : s.dims[op.b]));
            if (!cut.reverse.real && real)
                for (const auto &f : op.op->factors)
                    real &= real_product(f, op.b >= 0);
        }
        auto reserve = [&](std::size_t count, std::size_t width) {
            detail::check_support(count, width, s.support_bytes - bytes);
            bytes += count * width;
        };
        reserve(s.size(), 2 * sizeof(int)); // return lookup and collision slots
        reserve(line, real ? sizeof(std::pair<int, Real>) : sizeof(std::pair<int, Complex>));
        for (int k = 0; k <= cut.order; ++k)
            reserve(cut.height(k), real ? sizeof(Real) : sizeof(Complex));
    }
};

template <class Scalar> struct Wave {
    std::vector<Scalar> value;
    bool back;
    Scalar &operator[](std::size_t i) {
        return value[i];
    }
};

template <class Scalar>
Series stream(const Space &s, std::span<const Action> bonds, const Plan &plan) {
    const auto &cut = *s.vacuum;
    const int n = cut.order;
    std::vector<int> back(s.size(), -1), slot(s.size(), -1);
    for (int i = 0; i < int(cut.rows.size()); ++i)
        back[cut.rows[i]] = i;
    std::vector<Wave<Scalar>> psi;
    psi.reserve(n + 1);
    for (int k = 0; k <= n; ++k)
        psi.push_back({std::vector<Scalar>(cut.height(k)), cut.back(k)});

    // Coalesce before multiplying by a wave amplitude. This preserves
    // cancellation and the input summation order of compressed assembly.
    // A row is read with the transpose, never the adjoint.
    std::vector<std::pair<int, Scalar>> line;
    line.reserve(plan.line);
    auto collect = [&](int i, std::span<const Action> ops, auto accept) {
        line.clear();
        for (const auto &op : ops)
            s.projected(i, op, [&](int j, Complex z) {
                if (!accept(j))
                    return;
                Scalar a;
                if constexpr (std::is_same_v<Scalar, Real>) {
                    if (z.imag() != 0)
                        throw std::logic_error("complex transition in real vacuum kernel");
                    a = z.real();
                } else
                    a = z;
                if (slot[j] < 0) {
                    slot[j] = int(line.size());
                    line.emplace_back(j, a);
                } else
                    line[slot[j]].second += a;
            });
        for (const auto &item : line)
            slot[item.first] = -1;
    };

    // The first ceil(N/2) products scatter from occupied forward columns.
    // For odd N the middle product maps directly into return coordinates.
    // Later products gather only rows still close enough to the vacuum.
    int k = 0;
    auto apply = [&](const Wave<Scalar> &x) -> Wave<Scalar> & {
        auto &y = psi[++k];
        if (k <= (n + 1) / 2) {
            for (int col = 0; col < int(x.value.size()); ++col) {
                const auto amplitude = x.value[col];
                if (amplitude == Scalar{})
                    continue;
                collect(col, bonds, [&](int row) { return !y.back || back[row] >= 0; });
                for (const auto &[row, v] : line)
                    y[y.back ? back[row] : row] += v * amplitude;
            }
        } else {
            auto position = [&](int col) { return x.back ? back[col] : col; };
            for (int i = 0; i < int(y.value.size()); ++i) {
                collect(cut.rows[i], cut.reverse.ops, [&](int col) {
                    const int p = position(col);
                    return p >= 0 && p < int(x.value.size()) && x.value[p] != Scalar{};
                });
                // Match the original column-major matrix-vector product.
                std::sort(line.begin(), line.end(),
                          [](const auto &a, const auto &b) { return a.first < b.first; });
                for (const auto &[col, v] : line)
                    y[i] += v * x.value[position(col)];
            }
        }
        return y;
    };
    // Lower-order waves use a nested prefix on each side of the cut.
    // Across the cut, map each target back to the forward row number.
    auto subtract = [&](Wave<Scalar> &y, Real e, const Wave<Scalar> &x) {
        if (e == 0)
            return;
        if (y.back && !x.back) {
            for (int i = 1; i < int(y.value.size()); ++i) {
                const int row = cut.rows[i];
                if (row < int(x.value.size()))
                    y[i] -= e * x.value[row];
            }
        } else {
            for (std::size_t i = 1; i < std::min(y.value.size(), x.value.size()); ++i)
                y[i] -= e * x.value[i];
        }
    };
    Series result(n);
    ground_orders(
        psi, result.c, apply, [](Scalar z) { return checked_real(z, "ground-state energy"); },
        subtract,
        [&](std::size_t, const Wave<Scalar> &, Wave<Scalar> &y) {
            // The RHS was accumulated directly in the new wave.
            // Space certified positive, nonresonant denominators.
            y[0] = 0;
            for (int i = 1; i < int(y.value.size()); ++i)
                y[i] /= -s.energies[y.back ? cut.rows[i] : i];
        });
    return result;
}
} // namespace

std::size_t Space::vacuum_workspace() const {
    return Plan(*this).bytes;
}

Series Space::streamed_vacuum_energy(std::span<const Action> actions) const {
    const Plan plan(*this);
    return plan.real ? stream<Real>(*this, actions, plan) : stream<Complex>(*this, actions, plan);
}
} // namespace glc::local_detail
