#include "glc/json_api.hpp"
#include "glc/nlce.hpp"
#include "../src/classical.hpp"
#include "glc/symmetry.hpp"
#include "glc/static_response.hpp"
#include "glc/spin_tensors.hpp"
#include "glc/pade.hpp"
#include "glc/entropy.hpp"
#include <crystal_geometry/geometry.hpp>
#include <cmath>
#include <memory>
#include <sstream>
#include <iomanip>
#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using namespace glc;
void bind_pade_analysis(py::module_ &, py::class_<Pade> &);
static Series checked_series(const std::vector<Real> &coefficients) {
    if (coefficients.empty())
        throw std::invalid_argument("a series needs at least one coefficient");
    for (Real c : coefficients)
        if (!std::isfinite(c))
            throw std::invalid_argument("series coefficients must be finite");
    Series s;
    s.c = coefficients;
    return s;
}
static std::vector<std::string> hex_coefficients(const std::vector<Real> &coefficients) {
    std::vector<std::string> out;
    for (Real value : coefficients) {
        std::ostringstream text;
        text << std::hexfloat << value;
        out.push_back(text.str());
    }
    return out;
}
PYBIND11_MODULE(_native, m) {
    m.doc() = "Native linked-cluster calculation and series analysis";
    m.attr("__version__") = GLC_VERSION;
#ifdef GLC_HAVE_SPGLIB
    m.attr("has_spglib") = true;
#else
    m.attr("has_spglib") = false;
#endif
    m.attr("has_exact") = has_exact();
    m.attr("has_quad") = has_quad();
    m.attr("has_xdiag") = glc::has_xdiag();
    m.attr("has_nlce_cuda") = glc::has_nlce_cuda();
    m.def("nlce_cuda_available", &glc::nlce_cuda_available);
    m.attr("has_nlce_mkl") = glc::has_nlce_mkl();
    m.def("neighbours",
          [](const std::vector<crystal_geometry::point> &vectors,
             const std::vector<crystal_geometry::point> &sites, int shell, double tolerance) {
              const crystal_geometry::cell cell(vectors, sites);
              py::list links;
              for (const auto &b : crystal_geometry::neighbours(cell, shell, tolerance))
                  links.append(py::make_tuple(b.i, b.j, b.shift));
              return links;
          });
    m.def("spatial_operations", [](int dimension, const std::array<std::array<Real, 3>, 3> &rows,
                                    const std::vector<std::array<Real, 3>> &positions,
                                    const std::vector<int> &types, Real tolerance) {
        if (positions.size() != types.size())
            throw std::invalid_argument("expected one label per basis position");
        Model geometry;
        geometry.dimension = dimension;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                geometry.lattice(i, j) = rows[i][j];
        for (std::size_t i = 0; i < types.size(); ++i) {
            auto &atom = geometry.atoms.emplace_back();
            atom.position = Vec3(positions[i].data());
            atom.twice_spin = types[i];
        }
        py::list result;
        for (auto &op : spatial_operations(geometry, tolerance))
            result.append(py::make_tuple(op.rotation, op.basis_map, op.basis_shift));
        return result;
    });
    m.def(
        "spin_tensor",
        [](int twice_spin, int rank, int q) {
            static thread_local int last = 0;
            static thread_local std::unique_ptr<SpinTensorBasis> cached;
            if (!cached || last != twice_spin) {
                cached = std::make_unique<SpinTensorBasis>(twice_spin);
                last = twice_spin;
            }
            Matrix t = cached->tensor(rank, q);
            std::vector<std::vector<Complex>> rows(t.rows(), std::vector<Complex>(t.cols()));
            for (int i = 0; i < t.rows(); ++i)
                for (int j = 0; j < t.cols(); ++j)
                    rows[i][j] = t(i, j);
            return rows;
        },
        py::arg("twice_spin"), py::arg("rank"), py::arg("q"),
        "Normalized T[k,q] in descending Sz order, with T[k,k] proportional to (S+)^k.");
    m.def(
        "spin_multipoles",
        [](const std::vector<std::vector<Complex>> &rows) {
            if (rows.size() < 2 || rows.size() > 101)
                throw std::invalid_argument("operator dimension must be in 2..101");
            Matrix h(rows.size(), rows.size());
            for (int i = 0; i < h.rows(); ++i) {
                if (rows[i].size() != rows.size())
                    throw std::invalid_argument("spin operator must be square");
                for (int j = 0; j < h.cols(); ++j)
                    h(i, j) = rows[i][j];
            }
            return SpinTensorBasis(int(rows.size()) - 1).decompose(h);
        },
        py::arg("operator"), "Coefficients Tr(T[k,q]^dagger H) indexed by [k][k+q].");
    m.def("classical_info_json", [](const std::string &text) {
        return classical_json(nlohmann::json::parse(text), -1, {}, true).dump();
    });
    m.def("thermal_covariance_json", [](const std::string &text) {
        py::gil_scoped_release release;
        return thermal_covariance_json(nlohmann::json::parse(text)).dump();
    });
    m.def("static_correlation",
          [](std::vector<Complex> a, std::vector<Complex> b, std::vector<Complex> connected) {
              StaticResult r;
              r.means = {std::move(a), std::move(b)};
              if (!connected.empty())
                  r.covariance.emplace(HoppingKey{0, 1, {}}, std::move(connected));
              return r.correlation(0, 1);
          });
#ifdef GLC_HAVE_OPENMP
    m.attr("has_openmp") = true;
#else
    m.attr("has_openmp") = false;
#endif
    m.def(
        "run_json",
        [](const std::string &text, int order, py::object callback,
           const std::string &file_overrides, bool coupled) {
            if (order < -1)
                throw std::invalid_argument("order must be nonnegative");
            if (!callback.is_none() && !PyCallable_Check(callback.ptr()))
                throw std::invalid_argument("progress must be callable");
            Progress progress;
            // A shared holder keeps all Python reference counting under the GIL.
            auto holder = std::make_shared<py::object>(std::move(callback));
            if (!holder->is_none())
                progress = [holder](std::size_t size, std::size_t count) {
                    py::gil_scoped_acquire acquire;
                    (*holder)(size, count);
                };
            std::string output;
            {
                py::gil_scoped_release release;
                if (coupled) {
                    if (!file_overrides.empty() || order != -1)
                        throw std::invalid_argument("coupled requires a complete input mapping");
                    output = coupled_json(nlohmann::json::parse(text), std::move(progress)).dump();
                } else if (file_overrides.empty())
                    output =
                        run_json(nlohmann::json::parse(text), order, std::move(progress)).dump();
                else {
                    auto overrides = nlohmann::json::parse(file_overrides);
                    if (order >= 0)
                        overrides["expansion"]["order"] = order;
                    output = run_json_string(text, overrides, std::move(progress));
                }
            }
            return output;
        },
        py::arg("input"), py::arg("order") = -1, py::arg("progress") = py::none(),
        py::arg("file_overrides") = "", py::arg("coupled") = false);
    m.def("quad_json", [](const std::string &operation, const std::string &text,
                          const std::string &options, py::object callback) {
        if (!callback.is_none() && !PyCallable_Check(callback.ptr()))
            throw std::invalid_argument("progress must be callable");
        Progress progress;
        if (!callback.is_none())
            progress = [&callback](std::size_t size, std::size_t count) {
                py::gil_scoped_acquire acquire;
                callback(size, count);
            };
        py::gil_scoped_release release;
        return quad_json(operation, text, options, std::move(progress));
    }, py::arg("operation"), py::arg("input"), py::arg("options") = "{}",
       py::arg("progress") = py::none());
    m.def("internal_symmetry_json", [](const std::string &text) {
        auto input = nlohmann::json::parse(text);
        py::gil_scoped_release release;
        return internal_symmetry_json(input).dump();
    });
    m.def("symmetry_json", [](const std::string &text) {
        auto input = nlohmann::json::parse(text);
        py::gil_scoped_release release;
        return symmetry_json(input).dump();
    });
    m.def("band_branches_json",[](const std::string &text,const std::string &momenta,
                                      const std::string &direction,int order){
        py::gil_scoped_release release;
        return band_branches_json(nlohmann::json::parse(text),nlohmann::json::parse(momenta),
                                  nlohmann::json::parse(direction),order).dump();
    });
    m.def(
        "spectrum_json",
        [](const std::string &text, const std::string &momenta, Real lambda, int order) {
            auto input = nlohmann::json::parse(text), points = nlohmann::json::parse(momenta);
            py::gil_scoped_release release;
            return spectrum_json(input, points, lambda, order).dump();
        },
        py::arg("result"), py::arg("momenta"), py::arg("lambda_value") = 1, py::arg("order") = -1);
    m.def("pair_weight_series_json", [](const std::string &text, const std::string &momenta) {
        py::gil_scoped_release release;
        return pair_weight_series_json(nlohmann::json::parse(text), nlohmann::json::parse(momenta)).dump();
    });
    m.def("pair_bound_series_json", [](const std::string &text, const std::string &momenta,
                                       int order, int cutoff, int mesh, std::size_t max_dimension,
                                       Real tolerance, int parity, int axis, int exchange, bool fixed) {
        py::gil_scoped_release release;
        auto input = nlohmann::json::parse(text), points = nlohmann::json::parse(momenta);
        return pair_bound_series_json(input, points, {cutoff, order, mesh, max_dimension, tolerance, parity, axis, exchange, fixed})
            .dump();
    });
    m.def("pair_spectrum_json", [](const std::string &text, const std::string &momenta, Real lambda,
                                   int order, int cutoff, int mesh, std::size_t max_dimension,
                                   const std::vector<Real> &frequencies, Real eta) {
        py::gil_scoped_release release;
        auto input = nlohmann::json::parse(text), points = nlohmann::json::parse(momenta);
        return pair_spectrum_json(input, points, lambda,
                                  {cutoff, order, mesh, max_dimension, frequencies, eta})
            .dump();
    });
    m.def("coupled_spectrum_json", [](const std::string &text, const std::string &momenta,
                                      Real lambda, int order, int cutoff, int mesh,
                                      std::size_t max_dimension,
                                      const std::vector<Real> &frequencies, Real eta) {
        py::gil_scoped_release release;
        return coupled_spectrum_json(nlohmann::json::parse(text), nlohmann::json::parse(momenta),
                                     lambda, {cutoff, order, mesh, max_dimension, frequencies, eta})
            .dump();
    });
    py::class_<Series>(m, "Series")
        .def(py::init(&checked_series), py::arg("coefficients"))
        .def_property_readonly("coefficients", [](const Series &s) { return s.c; })
        .def_property_readonly("coefficients_hex", [](const Series &s) { return hex_coefficients(s.c); })
        .def_property_readonly("order", &Series::order)
        .def("truncate", [](const Series &s, std::size_t order) {
            if (order > s.order()) throw std::invalid_argument("cannot invent coefficients beyond the known order");
            Series out = s;
            out.c.resize(order + 1);
            return out;
        })
        .def("evaluate", &Series::evaluate)
        .def("derivative", &Series::derivative)
        .def("integral", &Series::integral, py::arg("constant") = 0)
        .def("shifted", &Series::shifted)
        .def("reciprocal", &reciprocal)
        .def("logarithm", &logarithm)
        .def("power", &power)
        .def("compose", &compose)
        .def("reversion", &reversion)
        .def("add", [](const Series &a, const Series &b) { return a + b; })
        .def("subtract", [](const Series &a, const Series &b) { return a - b; })
        .def("multiply", [](const Series &a, const Series &b) { return a * b; })
        .def("divide", [](const Series &a, const Series &b) { return a / b; })
        .def("scale", [](const Series &a, Real b) { return b * a; });
    auto pade_class = py::class_<Pade>(m, "Pade",
        "A fitted rational function. Use glc.pade or glc.dlog_pade.\n\n"
        "Read numerator and denominator in ascending powers. Inspect poles, zeros "
        "and pole_diagnostics() before evaluating beyond the expansion point.");
    pade_class
        .def_readonly("numerator", &Pade::numerator,
                      "Numerator coefficients in ascending powers of x.")
        .def_readonly("denominator", &Pade::denominator,
                      "Denominator coefficients in ascending powers of x, starting at one.")
        .def_property_readonly("numerator_hex", [](const Pade &p) { return hex_coefficients(p.numerator); },
                               "Numerator coefficients as hexadecimal floating-point strings.")
        .def_property_readonly("denominator_hex", [](const Pade &p) { return hex_coefficients(p.denominator); },
                               "Denominator coefficients as hexadecimal floating-point strings.")
        .def_readonly("poles", &Pade::poles,
                      "Roots of the fitted denominator, including near cancellations.")
        .def_readonly("zeros", &Pade::zeros,
                      "Roots of the fitted numerator, including near cancellations.")
        .def_readonly("reciprocal_condition", &Pade::reciprocal_condition,
                      "Estimated reciprocal condition number of the scaled fit. Small values warn of sensitivity.")
        .def_readonly("origin_power", &Pade::origin_power,
                      "For Dlog fits, evaluate(x) adds origin_power/x to the rational part.")
        .def_readonly("is_dlog", &Pade::is_dlog,
                      "True for a fit to the logarithmic derivative.")
        .def_readonly("near_cancellations", &Pade::near_cancellations,
                      "Number of poles close to a zero. Inspect pole_diagnostics() for individual flags.")
        .def("evaluate", &Pade::evaluate, py::arg("x"),
             "Evaluate the fitted function at real x. For Dlog fits this gives f'/f.");
    bind_pade_analysis(m, pade_class);
    m.def("pade", &pade, py::call_guard<py::gil_scoped_release>());
    m.def("_dlog_origin", &dlog_origin);
    m.def("dlog_pade", &dlog_pade, py::call_guard<py::gil_scoped_release>());
    py::class_<DifferentialApproximant>(m, "DifferentialApproximant",
        "A fit to P f' + Q f = R. Construct with glc.differential_approximant.\n\n"
        "The coefficients p, q and r are in ascending powers. Check singularities "
        "before integrating from the initial value at the origin.")
        .def_readonly("p", &DifferentialApproximant::p,
                      "Coefficients of P multiplying the derivative, in ascending powers.")
        .def_readonly("q", &DifferentialApproximant::q,
                      "Coefficients of Q multiplying the function, in ascending powers.")
        .def_readonly("r", &DifferentialApproximant::r,
                      "Coefficients of the right-hand side R, in ascending powers.")
        .def_readonly("singularities", &DifferentialApproximant::singularities,
                      "Roots of P. A root can be removable for a particular solution.")
        .def_readonly("initial", &DifferentialApproximant::initial,
                      "Value of the function at x = 0.")
        .def_readonly("reciprocal_condition", &DifferentialApproximant::reciprocal_condition,
                      "Estimated reciprocal condition number of the scaled fit. Small values warn of sensitivity.")
        .def("evaluate", &DifferentialApproximant::evaluate_double, py::arg("x"),
             py::arg("relative_tolerance") = 1e-10L, py::arg("absolute_tolerance") = 1e-12L,
             "Integrate to x with the specified relative and absolute tolerances.",
             py::call_guard<py::gil_scoped_release>());
    m.def("differential_approximant", &differential_approximant,
          py::call_guard<py::gil_scoped_release>());
    m.def("ida_table_json", [](const Series &s, Real at, int degree, const std::string &name) {
        py::gil_scoped_release release;
        return ida_table_json(s, at, degree, name).dump();
    });
    py::enum_<EntropyRegularization>(m, "EntropyRegularization")
        .value("OriginalPower", EntropyRegularization::OriginalPower)
        .value("FractionalPower", EntropyRegularization::FractionalPower);
    py::class_<EntropyPoint>(m, "EntropyPoint")
        .def_readonly("energy", &EntropyPoint::energy,
                      "Energy per spin.")
        .def_readonly("entropy", &EntropyPoint::entropy,
                      "Entropy per spin in units of k_B.")
        .def_readonly("temperature", &EntropyPoint::temperature,
                      "Temperature in energy units.")
        .def_readonly("heat_capacity", &EntropyPoint::heat_capacity,
                      "Heat capacity per spin in units of k_B.")
        .def_readonly("free_energy", &EntropyPoint::free_energy,
                      "Free energy per spin.");
    py::class_<EntropyContinuation>(m, "EntropyContinuation",
        "An energy-parametrized thermodynamic curve fitted by glc.entropy_pade.\n\n"
        "The ground energy and heat-capacity exponent alpha are supplied inputs. "
        "Use evaluate_energy to obtain the temperature, entropy and heat capacity.")
        .def_readonly("regularizer", &EntropyContinuation::regularizer,
                      "Padé fit of the normalized regularizer, with y = 0 at infinite temperature and y = -1 at the ground state.")
        .def_property_readonly("regularizer_coefficients", [](const EntropyContinuation &e) {
            return e.regularizer_series.c;
        }, "Series of the normalized regularizer in ascending powers of the scaled energy y.")
        .def_property_readonly("regularizer_coefficients_hex", [](const EntropyContinuation &e) {
            return hex_coefficients(e.regularizer_series.c);
        }, "Regularizer coefficients as hexadecimal floating-point strings.")
        .def_readonly("ground_energy", &EntropyContinuation::ground_energy,
                      "Supplied ground-state energy per spin.")
        .def_readonly("infinite_temperature_energy", &EntropyContinuation::infinite_temperature_energy,
                      "Energy per spin at infinite temperature.")
        .def_readonly("infinite_temperature_entropy", &EntropyContinuation::infinite_temperature_entropy,
                      "Entropy per spin at infinite temperature in units of k_B.")
        .def_readonly("alpha", &EntropyContinuation::alpha,
                      "Assumed exponent in C/(N k_B) ~ A T^alpha.")
        .def_readonly("entropy_power", &EntropyContinuation::entropy_power,
                      "Exponent of the normalized entropy in the numerator of the regularizer.")
        .def_readonly("energy_power", &EntropyContinuation::energy_power,
                      "Exponent of the normalized energy above the ground state in the denominator of the regularizer.")
        .def("evaluate_energy", &EntropyContinuation::evaluate_energy, py::arg("energy"),
             "Evaluate at a specified energy per spin and return a thermodynamic point.")
        .def("low_temperature_amplitude", &EntropyContinuation::low_temperature_amplitude,
             "Return the fitted coefficient A in C/(N k_B) ~ A T^alpha at low temperature.");
    m.def("entropy_energy_series", &entropy_energy_series, py::call_guard<py::gil_scoped_release>());
    m.def("entropy_regularizer", &entropy_regularizer, py::call_guard<py::gil_scoped_release>());
    m.def("entropy_pade", &entropy_pade, py::call_guard<py::gil_scoped_release>());
}
