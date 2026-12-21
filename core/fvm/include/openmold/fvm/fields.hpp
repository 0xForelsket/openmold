#pragma once

#include <openmold/common/types.hpp>
#include <openmold/mesh/mesh.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace openmold::fvm {

/**
 * Cell-centered and face-centered Kokkos Device SoA state for 3D FVM Filling & Packing.
 *
 * All primary flow, thermal, rheology, multiphase VOF, solidification, weld-line, and
 * air-trap fields stay resident in Kokkos::DefaultExecutionSpace memory for GPU/CPU portability.
 */
struct FVMState {
  Index num_cells{0};
  Index num_faces{0};

  // --- Cell-centered velocity components [m/s] ---
  View1D<Real> ux;
  View1D<Real> uy;
  View1D<Real> uz;

  // --- Cell-centered thermodynamic & transport fields ---
  View1D<Real> p;          // Pressure [Pa]
  View1D<Real> T;          // Temperature [K]
  View1D<Real> rho;        // Mixture density [kg/m^3]
  View1D<Real> eta;        // Effective dynamic viscosity [Pa*s]
  View1D<Real> phi;        // Polymer volume fraction in [0, 1]
  View1D<Real> phi_old;    // Previous-step polymer volume fraction in [0, 1]
  View1D<Real> gamma_dot;  // Generalized shear-rate magnitude sqrt(2 D:D) [1/s]

  // --- Mold-filling diagnostics & solidification ---
  View1D<Real> fill_time;         // Melt-front arrival time [s] (-1 if unfilled)
  View1D<uint8_t> frozen;         // 1 if solidified (T <= T_no_flow and filled), else 0
  View1D<Real> weld_angle;        // Weld/meld impingement angle [deg] (180 = none, <135 = weld)
  View1D<uint8_t> air_trap_flag;  // 1 if isolated unvented air trap detected, else 0

  // --- Face-centered mass flux [kg/s] (positive from face owner -> neighbor) ---
  View1D<Real> mdot_f;

  FVMState() = default;

  explicit FVMState(const mesh::HybridMesh& mesh) {
    allocate(mesh.num_cells(), mesh.num_faces());
  }

  void allocate(Index n_cells, Index n_faces) {
    num_cells = n_cells;
    num_faces = n_faces;

    ux = View1D<Real>("fvm_ux", n_cells);
    uy = View1D<Real>("fvm_uy", n_cells);
    uz = View1D<Real>("fvm_uz", n_cells);
    p = View1D<Real>("fvm_p", n_cells);
    T = View1D<Real>("fvm_T", n_cells);
    rho = View1D<Real>("fvm_rho", n_cells);
    eta = View1D<Real>("fvm_eta", n_cells);
    phi = View1D<Real>("fvm_phi", n_cells);
    phi_old = View1D<Real>("fvm_phi_old", n_cells);
    gamma_dot = View1D<Real>("fvm_gamma_dot", n_cells);
    fill_time = View1D<Real>("fvm_fill_time", n_cells);
    frozen = View1D<uint8_t>("fvm_frozen", n_cells);
    weld_angle = View1D<Real>("fvm_weld_angle", n_cells);
    air_trap_flag = View1D<uint8_t>("fvm_air_trap_flag", n_cells);
    mdot_f = View1D<Real>("fvm_mdot_f", n_faces);

    initialize(0.0, 333.15, 1000.0, 100.0, 0.0);
  }

  void initialize(Real p0, Real T0, Real rho0, Real eta0, Real phi0) {
    auto ux_v = ux;
    auto uy_v = uy;
    auto uz_v = uz;
    auto p_v = p;
    auto T_v = T;
    auto rho_v = rho;
    auto eta_v = eta;
    auto phi_v = phi;
    auto phi_old_v = phi_old;
    auto gd_v = gamma_dot;
    auto ft_v = fill_time;
    auto frz_v = frozen;
    auto wa_v = weld_angle;
    auto at_v = air_trap_flag;
    auto mdot_v = mdot_f;

    const Real phi_clamped = std::clamp(phi0, 0.0, 1.0);
    const Real ft_init = (phi_clamped >= 0.5) ? 0.0 : -1.0;

    Kokkos::parallel_for(
        "fvm::init_cells", num_cells, KOKKOS_LAMBDA(const Index c) {
          ux_v(c) = 0.0;
          uy_v(c) = 0.0;
          uz_v(c) = 0.0;
          p_v(c) = p0;
          T_v(c) = T0;
          rho_v(c) = rho0;
          eta_v(c) = eta0;
          phi_v(c) = phi_clamped;
          phi_old_v(c) = phi_clamped;
          gd_v(c) = 0.0;
          ft_v(c) = ft_init;
          frz_v(c) = uint8_t{0};
          wa_v(c) = 180.0;
          at_v(c) = uint8_t{0};
        });

    Kokkos::parallel_for(
        "fvm::init_faces", num_faces, KOKKOS_LAMBDA(const Index f) { mdot_v(f) = 0.0; });
  }

  // --- Host-copy helpers for V&V, I/O, and Python SDK ---
  template <typename TVal>
  static std::vector<TVal> to_host_vector(const View1D<TVal>& v) {
    auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
    std::vector<TVal> out(h.extent(0));
    for (size_t i = 0; i < out.size(); ++i) out[i] = h(i);
    return out;
  }

  std::vector<Real> host_ux() const { return to_host_vector(ux); }
  std::vector<Real> host_uy() const { return to_host_vector(uy); }
  std::vector<Real> host_uz() const { return to_host_vector(uz); }
  std::vector<Real> host_p() const { return to_host_vector(p); }
  std::vector<Real> host_T() const { return to_host_vector(T); }
  std::vector<Real> host_rho() const { return to_host_vector(rho); }
  std::vector<Real> host_eta() const { return to_host_vector(eta); }
  std::vector<Real> host_phi() const { return to_host_vector(phi); }
  std::vector<Real> host_gamma_dot() const { return to_host_vector(gamma_dot); }
  std::vector<Real> host_fill_time() const { return to_host_vector(fill_time); }
  std::vector<uint8_t> host_frozen() const { return to_host_vector(frozen); }
  std::vector<Real> host_weld_angle() const { return to_host_vector(weld_angle); }
  std::vector<uint8_t> host_air_trap_flag() const { return to_host_vector(air_trap_flag); }
  std::vector<Real> host_mdot_f() const { return to_host_vector(mdot_f); }
};

}  // namespace openmold::fvm
