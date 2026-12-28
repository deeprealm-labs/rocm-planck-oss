#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include "hipstatevec/device_api.hpp"
namespace py = pybind11;
using namespace planck;

namespace {
// Keeps 2^n * sizeof(complex128) well inside 64 bits.
int checked_qubits(int n){
  if (n < 0 || n > 40)
    throw std::invalid_argument("num_qubits must be between 0 and 40");
  return n;
}

struct SV {
  int n;
  int dt;        // 0 = complex128, 1 = complex64
  void* d;
  SV(int n_, int dt_) : n(checked_qubits(n_)), dt(dt_), d(sv_alloc(n, dt_)) {}
  SV(int n_, int dt_, void* d_) : n(n_), dt(dt_), d(d_) {}
  ~SV(){ if (d) sv_free(d); }
  SV(const SV&) = delete;
  SV& operator=(const SV&) = delete;
  void require_c128(const char* op) const {
    if (dt != DT_C128)
      throw std::invalid_argument(std::string(op) + " requires a complex128 statevector");
  }
};
}  // namespace

PYBIND11_MODULE(_core, m){
  py::class_<SV>(m, "SV")
    .def(py::init([](int n, int dt){ return new SV(n, dt); }),
         py::arg("num_qubits"), py::arg("dtype") = 0)
    .def_readonly("num_qubits", &SV::n)
    .def_readonly("dtype", &SV::dt)
    .def("to_numpy", [](const SV& s){
      py::ssize_t size = py::ssize_t(1) << s.n;
      if (s.dt == DT_C64){
        py::array_t<std::complex<float>> arr(size);
        sv_to_host(s.d, s.n, s.dt, arr.mutable_data());
        return py::object(std::move(arr));
      }
      py::array_t<std::complex<double>> arr(size);
      sv_to_host(s.d, s.n, s.dt, arr.mutable_data());
      return py::object(std::move(arr));
    })
    .def_static("from_numpy", [](py::array arr){
      // infer dtype from the array: complex64 -> c64, else cast to complex128
      auto info = arr.request();
      int dt = (arr.dtype().kind() == 'c' && arr.itemsize() == 8) ? DT_C64 : DT_C128;
      py::array contig;
      if (dt == DT_C64)
        contig = py::array_t<std::complex<float>, py::array::c_style | py::array::forcecast>(arr);
      else
        contig = py::array_t<std::complex<double>, py::array::c_style | py::array::forcecast>(arr);
      auto ci = contig.request();
      int n = 0;
      while ((py::ssize_t(1) << n) < ci.size) ++n;
      if ((py::ssize_t(1) << n) != ci.size)
        throw std::invalid_argument("statevector size must be a power of two");
      return new SV(n, dt, sv_from_host(n, dt, ci.ptr));
    })
    .def("apply_1q", [](SV& s, py::array_t<std::complex<double>,
                        py::array::c_style | py::array::forcecast> u, int target){
      if (u.size() != 4) throw std::invalid_argument("u must be 2x2");
      sv_apply_1q(s.d, s.n, s.dt, target, static_cast<cplx*>(u.request().ptr));
    }, py::arg("u"), py::arg("target"))
    .def("apply_2q", [](SV& s, py::array_t<std::complex<double>,
                        py::array::c_style | py::array::forcecast> u, int q0, int q1){
      if (u.size() != 16) throw std::invalid_argument("u must be 4x4");
      sv_apply_2q(s.d, s.n, s.dt, q0, q1, static_cast<cplx*>(u.request().ptr));
    }, py::arg("u"), py::arg("q0"), py::arg("q1"))
    .def("apply_gates", [](SV& s,
                           py::array_t<int, py::array::c_style | py::array::forcecast> kinds,
                           py::array_t<int, py::array::c_style | py::array::forcecast> q0,
                           py::array_t<int, py::array::c_style | py::array::forcecast> q1,
                           py::array_t<double, py::array::c_style | py::array::forcecast> params){
      auto ng = kinds.size();
      if (q0.size() != ng || q1.size() != ng || params.size() != ng)
        throw std::invalid_argument("apply_gates: array length mismatch");
      sv_apply_gates(s.d, s.n, s.dt,
                     static_cast<int*>(kinds.request().ptr),
                     static_cast<int*>(q0.request().ptr),
                     static_cast<int*>(q1.request().ptr),
                     static_cast<double*>(params.request().ptr), int(ng));
    }, py::arg("kinds"), py::arg("q0"), py::arg("q1"), py::arg("params"))
    .def("scale", [](SV& s, std::complex<double> z){ sv_scale(s.d, s.n, s.dt, z); })
    // complex128-only (expectation + adjoint gradient)
    .def_static("alloc_null", [](int n){ return new SV(n, DT_C128, sv_alloc_null(checked_qubits(n))); })
    .def("pauli_expect", [](const SV& s, uint64_t xm, uint64_t zm, int yc){
      s.require_c128("pauli_expect");
      return sv_pauli_expect(s.d, s.n, xm, zm, yc);
    })
    .def("pauli_accum_from", [](SV& s, const SV& psi, uint64_t xm, uint64_t zm,
                                int yc, std::complex<double> coeff){
      s.require_c128("pauli_accum_from"); psi.require_c128("pauli_accum_from");
      sv_pauli_accum(psi.d, s.d, s.n, xm, zm, yc, coeff);
    })
    .def("vdot", [](const SV& a, const SV& b){
      a.require_c128("vdot"); b.require_c128("vdot");
      return sv_vdot(a.d, b.d, a.n);
    })
    .def("clone", [](const SV& s){
      s.require_c128("clone");
      return new SV(s.n, DT_C128, sv_clone(s.d, s.n));
    });
}
