#include "classical.hpp"
#include "glc/json_api.hpp"
#include "quad.hpp"
#include <charconv>
#include <limits>

namespace glc_quad {
namespace {
// nlohmann's default DOM stores a double, and the built-in text lexer
// has no overload for binary128. Use its validated SAX number tokens
// directly. The long-double lexer gives us the extended exponent range.
using Lexer = nlohmann::basic_json<std::map, std::vector, std::string, bool, std::int64_t,
                                   std::uint64_t, long double>;
class Reader final : public nlohmann::json_sax<Lexer> {
    Json root;
    std::vector<Json *> stack;
    std::string name;

    Json &put(Json item) {
        if (stack.empty())
            return root = std::move(item);
        Json &parent = *stack.back();
        if (parent.is_array())
            return parent.emplace_back(std::move(item));
        return parent[name] = std::move(item);
    }

  public:
    bool null() override {
        put(nullptr);
        return true;
    }
    bool boolean(bool x) override {
        put(x);
        return true;
    }
    bool number_integer(std::int64_t x) override {
        put(x);
        return true;
    }
    bool number_unsigned(std::uint64_t x) override {
        put(x);
        return true;
    }
    bool number_float(long double, const std::string &token) override {
        Real x;
        auto stop = token.data() + token.size();
        auto [end, ec] = std::from_chars(token.data(), stop, x);
        if (ec != std::errc{} || end != stop || !std::isfinite(x))
            throw std::invalid_argument("number outside finite binary128 range");
        put(x);
        return true;
    }
    bool string(std::string &x) override {
        put(std::move(x));
        return true;
    }
    bool binary(Lexer::binary_t &) override {
        return false;
    }
    bool key(std::string &key) override {
        if (stack.back()->contains(key))
            throw std::invalid_argument("duplicate JSON object key");
        name = std::move(key);
        return true;
    }
    bool start_object(std::size_t) override {
        stack.push_back(&put(Json::object()));
        return true;
    }
    bool end_object() override {
        stack.pop_back();
        return true;
    }
    bool start_array(std::size_t) override {
        stack.push_back(&put(Json::array()));
        return true;
    }
    bool end_array() override {
        stack.pop_back();
        return true;
    }
    bool parse_error(std::size_t, const std::string &, const Lexer::exception &e) override {
        throw std::invalid_argument(e.what());
    }
    Json parse(std::string_view text) {
        if (!Lexer::sax_parse(text, this))
            throw std::invalid_argument("invalid JSON input");
        return std::move(root);
    }
};

void append(std::string &s, const Json &x) {
    if (x.is_structured()) {
        const bool object = x.is_object();
        s += object ? '{' : '[';
        bool first = true;
        for (auto it = x.begin(); it != x.end(); ++it) {
            if (!first)
                s += ',';
            first = false;
            if (object) {
                s += nlohmann::json(it.key()).dump();
                s += ':';
            }
            append(s, *it);
        }
        s += object ? '}' : ']';
    } else if (x.is_number_float()) {
        auto v = x.get<Real>();
        if (!std::isfinite(v))
            throw std::overflow_error("nonfinite quad result");
        char buf[96];
        const auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::general);
        if (ec != std::errc{})
            throw std::runtime_error("binary128 serialization failed");
        std::string_view token(buf, end - buf);
        s += token;
        if (token.find_first_of(".eE") == std::string_view::npos)
            s += ".0";
    } else if (x.is_number_unsigned())
        s += std::to_string(x.get<std::uint64_t>());
    else if (x.is_number_integer())
        s += std::to_string(x.get<std::int64_t>());
    else if (x.is_boolean())
        s += x.get<bool>() ? "true" : "false";
    else if (x.is_string())
        s += nlohmann::json(x.get<std::string>()).dump();
    else if (x.is_null())
        s += "null";
    else
        throw std::invalid_argument("invalid output type");
}

Json evaluate(std::string_view operation, Json &input, const Json &options, Progress callback) {
    if (!options.is_object())
        throw std::invalid_argument("quad options must be a JSON object");
    if (operation == "run") {
        input.merge_patch(options);
    } else if (!options.empty()) {
        if (input.value("arithmetic", "") != "quad")
            throw std::invalid_argument("expected a saved quad result");
        const auto &q = options.at("momenta");
        int order = options.value("order", -1);
        if (operation == "band-series")
            return band_branches_json(input, q, options.value("direction", Json(nullptr)), order);
        if (operation == "spectrum")
            return spectrum_json(input, q, options.value("at", Real(1)), order);
        if (operation == "pair-weights")
            return pair_weight_series_json(input, q);
        int cutoff = options.value("cutoff", -1);
        int mesh = options.value("mesh", 32);
        auto maximum = options.value("max_dimension", std::size_t(2048));
        if (operation == "pair-bound-series")
            return pair_bound_series_json(
                input, q,
                {cutoff, order, mesh, maximum, options.value("tolerance", Real(1e-7L)),
                 options.value("relative_parity", -1), options.value("relative_axis", 0),
                 options.value("flavor_exchange", 0), options.value("fixed_cutoff", false)});
        PairSpectrumOptions p{cutoff,
                              order,
                              mesh,
                              maximum,
                              options.value("frequencies", std::vector<Real>{}),
                              options.value("eta", Real(0))};
        auto at = options.value("at", Real(1));
        if (operation == "pair-spectrum")
            return pair_spectrum_json(input, q, at, p);
        if (operation == "coupled-spectrum")
            return coupled_spectrum_json(input, q, at, p);
        throw std::invalid_argument("unknown quad spectrum operation");
    }
    auto &e = input.at("expansion");
    if (e.value("arithmetic", "quad") != "quad")
        throw std::invalid_argument("expected quad arithmetic");
    // The pre-existing floating capability checks apply to both precisions.
    e.erase("arithmetic");
    if (operation == "symmetry")
        return symmetry_json(input);
    if (operation == "internal-symmetry")
        return internal_symmetry_json(input);
    if (operation == "classical-info")
        return classical_json(input, -1, {}, true);
    Json out;
    if (operation == "run")
        out = run_json(input, -1, std::move(callback));
    else if (operation == "coupled")
        out = coupled_json(std::move(input), std::move(callback));
    else if (operation == "covariance")
        out = thermal_covariance_json(input);
    else
        throw std::invalid_argument("unknown quad calculation");
    out["arithmetic"] = "quad";
    out["arithmetic_decimal_digits"] = std::numeric_limits<Real>::digits10;
    out["arithmetic_significand_bits"] = std::numeric_limits<Real>::digits;
    if (out.contains("input"))
        out["input"]["expansion"]["arithmetic"] = "quad";
    return out;
}
} // namespace

std::string execute(std::string_view operation, std::string_view text, std::string_view options,
                    Callback progress) {
    auto input = Reader{}.parse(text);
    auto output = evaluate(operation, input, Reader{}.parse(options), std::move(progress));
    std::string encoded;
    append(encoded, output);
    return encoded;
}
} // namespace glc_quad
