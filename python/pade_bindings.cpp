#include "glc/pade.hpp"
#include <pybind11/complex.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sstream>

namespace py = pybind11;
using namespace glc;

namespace {
template <typename T> void option(py::dict &kwargs, const char *name, T &dest) {
    if (!kwargs.contains(name))
        return;
    auto value = kwargs.attr("pop")(name);
    if ((std::is_same_v<T, bool> && !py::isinstance<py::bool_>(value)) ||
        (!std::is_same_v<T, bool> && py::isinstance<py::bool_>(value)))
        throw py::type_error(std::string("invalid value for ") + name);
    try {
        dest = value.cast<T>();
    } catch (const py::cast_error &) {
        throw py::type_error(std::string("invalid value for ") + name);
    }
}

template <typename Options = PoleOptions> Options options(py::kwargs kwargs) {
    Options o;
    option(kwargs, "positive", o.positive);
    option(kwargs, "interval", o.interval);
    option(kwargs, "residue_sign", o.residue_sign);
    option(kwargs, "exclude_defective", o.exclude_defective);
    option(kwargs, "x_scale", o.x_scale);
    option(kwargs, "f_scale", o.f_scale);
    option(kwargs, "real_tolerance", o.real_tolerance);
    option(kwargs, "cancellation_tolerance", o.cancellation_tolerance);
    option(kwargs, "residue_tolerance", o.residue_tolerance);
    if constexpr (std::is_same_v<Options, PadeAnalysisOptions>) {
        option(kwargs, "dlog", o.dlog);
        option(kwargs, "max_degree", o.max_degree);
        option(kwargs, "min_order", o.min_order);
        option(kwargs, "min_fits", o.min_fits);
        option(kwargs, "min_orders", o.min_orders);
        option(kwargs, "match_tolerance", o.match_tolerance);
    }
    if (kwargs.size())
        throw py::type_error("unknown pole option: " +
                             py::str(kwargs.begin()->first).cast<std::string>());
    return o;
}

std::string summary(const PadeAnalysis &a) {
    std::ostringstream out;
    out.precision(8);
    out << "[m/n]  order  pole (re,im)  residue (re,im)  flags / exclusions\n";
    size_t i = 0;
    for (const auto &row : a.approximants) {
        auto prefix = [&]() { out << '[' << row.m << '/' << row.n << "]  " << row.order << "  "; };
        if (!row.fit || row.fit->poles.empty()) {
            prefix();
            out << (row.fit ? "no poles" : row.reason) << '\n';
            continue;
        }
        for (size_t j = 0; j < row.fit->poles.size(); ++j) {
            prefix();
            const auto &p = a.poles.at(i++);
            out << p.position << "  ";
            if (p.residue)
                out << *p.residue;
            else
                out << '-';
            for (const auto &flag : p.flags)
                out << ' ' << flag;
            if (!p.reasons.empty()) {
                out << " / excluded";
                for (const auto &reason : p.reasons)
                    out << ' ' << reason;
            }
            out << '\n';
        }
    }
    const auto &c = a.consensus;
    out << "Consensus " << c.status;
    if (c.position)
        out << "  pole " << *c.position << "  spread " << *c.spread << "  residue " << *c.residue
            << "  (" << c.fits << " fits, " << c.by_order.size() << " orders)";
    return out.str();
}
} // namespace

void bind_pade_analysis(py::module_ &m, py::class_<Pade> &fit) {
    py::class_<PadePole>(m, "PadePole")
        .def_readonly("m", &PadePole::m)
        .def_readonly("n", &PadePole::n)
        .def_readonly("order", &PadePole::order)
        .def_readonly("position", &PadePole::position)
        .def_readonly("residue", &PadePole::residue)
        .def_readonly("nearest_zero", &PadePole::nearest_zero)
        .def_readonly("zero_distance", &PadePole::zero_distance)
        .def_readonly("relative_separation", &PadePole::relative_separation)
        .def_readonly("nearest_pole_distance", &PadePole::nearest_pole_distance)
        .def_readonly("condition", &PadePole::condition)
        .def_readonly("scaled_residue", &PadePole::scaled_residue)
        .def_readonly("defective", &PadePole::defective)
        .def_readonly("flags", &PadePole::flags)
        .def_readonly("reasons", &PadePole::reasons);
    py::class_<PoleSelection>(m, "PoleSelection")
        .def_readonly("status", &PoleSelection::status)
        .def_readonly("position", &PoleSelection::position)
        .def_readonly("residue", &PoleSelection::residue)
        .def_readonly("candidates", &PoleSelection::candidates)
        .def_readonly("rejected", &PoleSelection::rejected);
    py::class_<PadeRow>(m, "PadeRow")
        .def_readonly("m", &PadeRow::m)
        .def_readonly("n", &PadeRow::n)
        .def_readonly("order", &PadeRow::order)
        .def_readonly("fit", &PadeRow::fit)
        .def_readonly("reason", &PadeRow::reason)
        .def_property_readonly("status",
                               [](const PadeRow &row) { return row.fit ? "fit" : "rejected"; });
    py::class_<PoleOrder>(m, "PoleOrder")
        .def_readonly("order", &PoleOrder::order)
        .def_readonly("fits", &PoleOrder::fits)
        .def_readonly("position", &PoleOrder::position)
        .def_readonly("residue", &PoleOrder::residue);
    py::class_<PoleBranch>(m, "PoleBranch")
        .def_readonly("members", &PoleBranch::members)
        .def_readonly("by_order", &PoleBranch::by_order)
        .def_readonly("position", &PoleBranch::position)
        .def_readonly("residue", &PoleBranch::residue)
        .def_readonly("spread", &PoleBranch::spread)
        .def_readonly("residue_spread", &PoleBranch::residue_spread)
        .def_readonly("stable", &PoleBranch::stable);
    py::class_<PoleConsensus>(m, "PoleConsensus")
        .def_readonly("status", &PoleConsensus::status)
        .def_readonly("position", &PoleConsensus::position)
        .def_readonly("residue", &PoleConsensus::residue)
        .def_readonly("spread", &PoleConsensus::spread)
        .def_readonly("residue_spread", &PoleConsensus::residue_spread)
        .def_readonly("fits", &PoleConsensus::fits)
        .def_readonly("by_order", &PoleConsensus::by_order);
    py::class_<PadeAnalysis>(m, "PadeAnalysis")
        .def_readonly("approximants", &PadeAnalysis::approximants)
        .def_readonly("poles", &PadeAnalysis::poles)
        .def_readonly("rejected", &PadeAnalysis::rejected)
        .def_readonly("branches", &PadeAnalysis::branches)
        .def_readonly("consensus", &PadeAnalysis::consensus)
        .def("__str__", &summary);
    fit.def(
           "pole_diagnostics",
           [](const Pade &p, py::kwargs kw) { return p.pole_diagnostics(options(kw)); },
           "Report all raw poles with signed residues, conditioning, flags and exclusion reasons.")
        .def(
            "select_pole", [](const Pade &p, py::kwargs kw) { return p.select_pole(options(kw)); },
            "Select a unique pole. Optional filters include positive, interval and residue_sign.");
    m.def("pade_analysis", [](const Series &s, py::kwargs kw) {
        auto o = options<PadeAnalysisOptions>(kw);
        py::gil_scoped_release release;
        return pade_analysis(s, o);
    });
}
