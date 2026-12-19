#include "glc/json_api.hpp"
#include "glc/pade.hpp"
#include "pade_cli.hpp"
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numbers>
#include <stdexcept>
using json = nlohmann::json;
using namespace glc;
static std::string read_text(const char *filename) {
    std::ifstream f(filename);
    if (!f)
        throw std::runtime_error(std::string("cannot open ") + filename);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
int main(int argc, char **argv) {
    try {
        if (argc < 3 || std::string(argv[1]) == "--help") {
            std::cout << "Usage:\n  glc symmetry MODEL.json [--internal]\n  glc run MODEL.json [--order N] "
                         "[--arithmetic floating|quad|rational] "
                         "[--symmetry|--no-symmetry] [--no-cache] [--no-pruning]\n  glc pade "
                         "SERIES.json M N "
                         "[--series NAME] [--dlog] [--at X] [--diagnostics] [pole options]\n"
                         "  glc pade-analysis SERIES.json [--series NAME] [--dlog] [--max-degree N]\n"
                         "    [--min-order N] [--min-orders N] [--min-fits N] [--match-tolerance X]\n"
                         "    [pole options: --positive --interval LO HI --residue-sign -1|0|1\n"
                         "     --include-defective --real-tolerance X --cancellation-tolerance X\n"
                         "     --residue-tolerance X --x-scale X --f-scale F]\n  glc pade-table SERIES.json "
                         "[--series NAME] [--dlog] [--at X] [--max-degree N]\n  glc ida-table "
                         "SERIES.json "
                         "[--series NAME] [--at X] [--max-degree N]\n\n"
                         "  glc spectrum RESULT.json --momenta POINTS [--at X] [--order N]\n"
                         "  glc band-series RESULT.json --momenta POINTS [--direction VECTOR] [--order N]\n  glc pair-spectrum RESULT.json --momenta '[[0],[0.5]]' --cutoff R\n"
                         "    [--order N] [--at X] [--mesh M] [--max-dimension D]\n"
                         "    [--frequencies '[4.5,4.75,5]' --eta 0.05]\n\n"
                         "  glc pair-weights RESULT.json --momenta '[[0],[0.5]]'\n"
                         "  glc pair-bound-series RESULT.json --momenta '[[0],[0.5]]' [--cutoff R [--fixed-cutoff]]\n"
                         "    [--order N] [--mesh M] [--max-dimension D] [--tolerance X]\n"
                         "    [--relative-parity 0|1] [--relative-axis I] [--flavor-exchange -1|1]\n\n"
                         "Results are JSON on stdout; progress is on stderr.\n";
            return argc >= 2 && std::string(argv[1]) == "--help" ? 0 : 1;
        }
        std::string command = argv[1];
        auto text = read_text(argv[2]);
        json input = command == "run" ? json::object() : json::parse(text), output;
        bool wide = input.is_object() && (input.value("arithmetic", "") == "quad" ||
            (input.contains("expansion") && input.at("expansion").value("arithmetic", "") == "quad"));
        auto emit_quad = [&](std::string_view task, const json &options = json::object()) {
            std::cout << quad_json(task, text, options.dump()) << '\n';
            return 0;
        };
        if (input.contains("coefficient_encoding"))
            throw std::invalid_argument(
                "convert exact coefficients explicitly before numerical analysis");
        if (command == "run") {
            int order = -1;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--order" && i + 1 < argc) {
                    auto arg = std::string(argv[++i]);
                    std::size_t consumed = 0;
                    order = std::stoi(arg, &consumed);
                    if (order < 0 || consumed != arg.size())
                        throw std::invalid_argument("order must be a nonnegative integer");
                } else if (a == "--arithmetic" && i + 1 < argc)
                    input["expansion"]["arithmetic"] = argv[++i];
                else if (a == "--symmetry")
                    input["symmetry"]["enabled"] = true;
                else if (a == "--no-symmetry")
                    input["symmetry"]["enabled"] = false;
                else if (a == "--no-pruning")
                    input["limits"]["selection_rules"] = false;
                else if (a == "--no-cache")
                    input["limits"]["kernel_cache_bytes"] = 0;
                else
                    throw std::invalid_argument("unknown/incomplete argument: " + a);
            }
            auto progress = [](std::size_t size, std::size_t count) {
                std::cerr << "cluster support " << size << ": " << count << " classes/states\n";
            };
            // An iterative backend may print diagnostics on stdout during
            // recovery. Reserve stdout for JSON in this command-line process.
            auto encoded = [&] {
                struct Restore {
                    std::streambuf *previous;
                    ~Restore() { std::cout.rdbuf(previous); }
                } restore{std::cout.rdbuf(std::cerr.rdbuf())};
                return run_json_string(text, input, progress, order, 2);
            }();
            if (encoded.find("grading_warning") != std::string::npos) {
                auto result = json::parse(encoded);
                for (auto key : {"two_particle", "isolated_pair"})
                    if (result.contains(key) && result.at(key).contains("grading_warning"))
                        std::cerr << "warning: " << result.at(key).at("grading_warning").get<std::string>()
                                  << '\n';
            }
            std::cout << encoded << '\n';
            return 0;
        } else if (command == "band-series" || command == "spectrum") {
            bool series = command == "band-series";
            json points, direction;
            Real lambda = 1;
            int order = -1;
            for (int i = 3; i < argc; ++i) {
                std::string arg = argv[i];
                if (++i >= argc)
                    throw std::invalid_argument("missing value for " + arg);
                auto value = json::parse(argv[i]);
                if (arg == "--momenta")
                    points = value;
                else if (series && arg == "--direction")
                    direction = value;
                else if (!series && arg == "--at" && value.is_number())
                    lambda = value.get<Real>();
                else if (arg == "--order" && value.is_number_integer() && value >= 0 && value <= 32)
                    order = value.get<int>();
                else
                    throw std::invalid_argument("invalid " + command + " argument " + arg);
            }
            if (wide)
                return emit_quad(command, {{"momenta", points}, {"at", lambda},
                                           {"direction", direction}, {"order", order}});
            output = series ? band_branches_json(input, points, direction, order)
                            : spectrum_json(input, points, lambda, order);
        } else if (command == "pair-weights") {
            if (argc != 5 || std::string(argv[3]) != "--momenta")
                throw std::invalid_argument("pair-weights requires --momenta");
            auto points = json::parse(argv[4]);
            if (wide)
                return emit_quad(command, {{"momenta", points}});
            output = pair_weight_series_json(input, points);
        } else if (command == "pair-spectrum" || command == "pair-bound-series") {
            bool series = command == "pair-bound-series";
            PairSeriesOptions formal;
            PairSpectrumOptions options;
            json momenta;
            Real lambda = 1;
            for (int i = 3; i < argc; ++i) {
                std::string flag = argv[i];
                if (series && flag == "--fixed-cutoff") {
                    formal.fixed_cutoff = true;
                    continue;
                }
                if (i + 1 >= argc)
                    throw std::invalid_argument("missing value for " + flag);
                auto value = json::parse(argv[++i]);
                if (flag == "--momenta")
                    momenta = std::move(value);
                else if (series && flag == "--relative-parity" && value.is_number_integer() &&
                         (value == 0 || value == 1))
                    formal.relative_parity = value.get<int>();
                else if (series && flag == "--relative-axis" && value.is_number_integer() &&
                         value >= 0 && value <= 2)
                    formal.relative_axis = value.get<int>();
                else if (series && flag == "--flavor-exchange" && value.is_number_integer() &&
                         (value == -1 || value == 1))
                    formal.flavor_exchange = value.get<int>();
                else if (series && flag == "--tolerance" && value.is_number())
                    formal.tolerance = value.get<Real>();
                else if (!series && flag == "--at" && value.is_number())
                    lambda = value.get<Real>();
                else if (!series && flag == "--frequencies" && value.is_array() && !value.empty()) {
                    for (const auto &w : value)
                        if (!w.is_number())
                            throw std::invalid_argument("pair frequencies must be numeric");
                    options.frequencies = value.get<std::vector<Real>>();
                } else if (!series && flag == "--eta" && value.is_number() && value > 0)
                    options.eta = value.get<Real>();
                else if (value.is_number_integer() && value >= 0 &&
                         value <= std::numeric_limits<int>::max()) {
                    if (flag == "--order")
                        options.order = value.get<int>();
                    else if (series && flag == "--cutoff")
                        formal.cutoff = value.get<int>();
                    else if (flag == "--cutoff")
                        options.cutoff = value.get<int>();
                    else if (flag == "--mesh")
                        options.mesh = value.get<int>();
                    else if (flag == "--max-dimension")
                        options.max_dimension = value.get<int>();
                    else
                        throw std::invalid_argument("unknown " + command + " argument: " + flag);
                } else
                    throw std::invalid_argument("invalid " + command + " argument: " + flag);
            }
            if (wide)
                return emit_quad(command, {{"momenta", momenta}, {"at", lambda},
                    {"cutoff", series ? formal.cutoff : options.cutoff}, {"order", options.order},
                    {"mesh", options.mesh}, {"max_dimension", options.max_dimension},
                    {"eta", options.eta}, {"frequencies", options.frequencies},
                    {"fixed_cutoff", formal.fixed_cutoff}, {"relative_parity", formal.relative_parity},
                    {"relative_axis", formal.relative_axis}, {"flavor_exchange", formal.flavor_exchange},
                    {"tolerance", formal.tolerance}});
            if (series) {
                formal.order = options.order;
                formal.mesh = options.mesh;
                formal.max_dimension = options.max_dimension;
                output = pair_bound_series_json(input, momenta, formal);
            } else
                output = pair_spectrum_json(input, momenta, lambda, options);
        } else if (command == "symmetry") {
            if (wide && (argc == 3 || (argc == 4 && std::string(argv[3]) == "--internal")))
                return emit_quad(argc == 3 ? "symmetry" : "internal-symmetry");
            if (argc == 3)
                output = symmetry_json(input);
            else if (argc == 4 && std::string(argv[3]) == "--internal")
                output = internal_symmetry_json(input);
            else
                throw std::invalid_argument("expected symmetry MODEL.json [--internal]");
        } else if (command == "pade" || command == "pade-analysis") {
            output = pade_cli::command(input, argc, argv, command == "pade-analysis");
        } else if (command == "ida-table") {
            Real at = 1;
            int degree = 3;
            std::string name;
            for (int i = 3; i < argc; ++i) {
                std::string argument = argv[i];
                if (argument == "--at" && i + 1 < argc)
                    at = std::stold(argv[++i]);
                else if (argument == "--max-degree" && i + 1 < argc)
                    degree = std::stoi(argv[++i]);
                else if (argument == "--series" && i + 1 < argc)
                    name = argv[++i];
                else
                    throw std::invalid_argument("unknown/incomplete argument: " + argument);
            }
            json coefficients = name.empty() ? (input.is_array() ? input : input.at("coefficients"))
                                             : input.at("series").at(name).at("coefficients");
            Series series;
            series.c = coefficients.get<std::vector<Real>>();
            output = ida_table_json(series, at, degree, name);
        } else if (command == "pade-table") {
            bool dlog = false, eval = false;
            Real at = 0;
            std::string name;
            int degree = 6;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--dlog")
                    dlog = true;
                else if (a == "--series" && i + 1 < argc)
                    name = argv[++i];
                else if (a == "--at" && i + 1 < argc) {
                    at = std::stold(argv[++i]);
                    eval = true;
                } else if (a == "--max-degree" && i + 1 < argc)
                    degree = std::stoi(argv[++i]);
                else
                    throw std::invalid_argument("unknown/incomplete argument: " + a);
            }
            if (degree < 1 || degree > 64)
                throw std::invalid_argument("table maximum degree must be 1..64");
            json coeff = name.empty() ? (input.is_array() ? input : input.at("coefficients"))
                                      : input.at("series").at(name).at("coefficients");
            Series s;
            s.c = coeff.get<std::vector<Real>>();
            if (s.c.empty())
                throw std::invalid_argument("empty coefficient array");
            for (auto x : s.c)
                if (!std::isfinite(x))
                    throw std::invalid_argument("nonfinite series coefficient");
            int available = int(s.order());
            if (dlog) {
                std::size_t first = 0;
                while (first < s.c.size() && s.c[first] == 0)
                    ++first;
                available -= int(first) + 1;
            }
            output = {{"series", name}, {"dlog", dlog}, {"approximants", json::array()}};
            std::vector<Real> eligible;
            for (int n = 1; n <= degree; ++n)
                for (int m = 0; m <= degree; ++m)
                    if (m + n <= available && std::abs(m - n) <= 2) {
                        json item = {{"m", m}, {"n", n}};
                        try {
                            auto p = dlog ? dlog_pade(s, m, n) : pade(s, m, n);
                            item.update(pade_cli::encode_pade(p));
                            item["status"] = "fit";
                            if (eval) {
                                bool interval_pole = false;
                                for (auto pole : p.poles)
                                    if (std::abs(pole.imag()) <
                                            1e-9 * (1 + std::abs(pole.real())) &&
                                        pole.real() * at > 0 &&
                                        std::abs(pole.real()) <= std::abs(at))
                                        interval_pole = true;
                                item["pole_between_origin_and_evaluation"] = interval_pole;
                                Real value = p.evaluate(at);
                                item["value"] = value;
                                if (!interval_pole && p.near_cancellations == 0 &&
                                    p.reciprocal_condition > 1e-12L && std::isfinite(value))
                                    eligible.push_back(value);
                            }
                        } catch (const std::exception &e) {
                            item["status"] = "rejected";
                            item["reason"] = e.what();
                        }
                        output["approximants"].push_back(std::move(item));
                    }
            if (eval) {
                output["evaluation_point"] = at;
                output["comparison_note"] =
                    "Spread is across fits with no intervening pole, no detected pole-zero "
                    "cancellation and reciprocal_condition>1e-12; it is not a statistical "
                    "uncertainty.";
                output["eligible_fits"] = eligible.size();
                if (!eligible.empty())
                    output["eligible_value_range"] = {
                        *std::min_element(eligible.begin(), eligible.end()),
                        *std::max_element(eligible.begin(), eligible.end())};
            }
        } else
            throw std::invalid_argument("unknown command: " + command);
        std::cout << output.dump(2) << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << '\n';
        return 2;
    }
}
