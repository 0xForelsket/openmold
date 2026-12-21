#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/materials/opms.hpp>

#include <Kokkos_Core.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace openmold;
using namespace openmold::materials;

namespace {

std::filesystem::path find_resins_dir() {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates = {
      fs::path("materials_db/resins"),
      fs::path("../materials_db/resins"),
      fs::path("../../materials_db/resins"),
      fs::path("../../../materials_db/resins"),
  };
#ifdef OPENMOLD_SOURCE_DIR
  candidates.insert(candidates.begin(), fs::path(OPENMOLD_SOURCE_DIR) / "materials_db/resins");
#endif
  for (const auto& c : candidates) {
    if (fs::exists(c / "generic_abs.json")) {
      return c;
    }
  }
  throw std::runtime_error("Could not locate materials_db/resins directory from current CWD");
}

}  // namespace

static_assert(std::is_trivially_copyable_v<PolymerMaterial>,
              "PolymerMaterial must be trivially copyable for Kokkos GPU/device capture");

TEST_CASE("Cross-WLF rheology physics, shear-thinning, and no-flow cap", "[materials][tier1]") {
  const PolymerMaterial abs = make_generic_abs();

  // Zero-shear viscosity analytical check at T = 513.15 K, p = 0
  const Real T = 513.15;
  const Real dT = T - abs.cross_wlf.D2;
  const Real expected_eta0 =
      abs.cross_wlf.D1 * std::exp(-abs.cross_wlf.A1 * dT / (abs.cross_wlf.A2_tilde + dT));
  REQUIRE(abs.viscosity(0.0, T, 0.0) == Catch::Approx(expected_eta0).epsilon(1e-12));

  // Shear-thinning monotonicity: eta decreases strictly as shear rate increases
  const Real eta_1 = abs.viscosity(1.0, T, 0.0);
  const Real eta_100 = abs.viscosity(100.0, T, 0.0);
  const Real eta_1e4 = abs.viscosity(1.0e4, T, 0.0);
  REQUIRE(eta_1 < expected_eta0);
  REQUIRE(eta_100 < eta_1);
  REQUIRE(eta_1e4 < eta_100);
  REQUIRE(eta_1e4 > 0.0);

  // Temperature thinning: higher temperature -> lower viscosity
  REQUIRE(abs.viscosity(100.0, 533.15, 0.0) < abs.viscosity(100.0, 493.15, 0.0));

  // Pressure dependence when D3 > 0
  PolymerMaterial abs_p = abs;
  abs_p.cross_wlf.D3 = 2.0e-7;
  REQUIRE(abs_p.viscosity(100.0, T, 5.0e7) > abs_p.viscosity(100.0, T, 0.0));

  // Frozen-layer viscosity cap below no-flow temperature
  REQUIRE(abs.viscosity(1000.0, abs.cross_wlf.T_no_flow, 0.0) ==
          Catch::Approx(abs.cross_wlf.eta_max));
  REQUIRE(abs.viscosity(1000.0, 350.0, 0.0) == Catch::Approx(abs.cross_wlf.eta_max));
}

TEST_CASE("Power-law fluid analytical viscosity and incompressible density", "[materials][tier1]") {
  const Real K = 2500.0;
  const Real n = 0.45;
  const Real rho = 950.0;
  const Real cp_val = 2100.0;
  const Real k_val = 0.22;
  const PolymerMaterial pl = make_power_law_fluid(K, n, rho, cp_val, k_val);

  for (Real gd : {1.0, 10.0, 250.0, 5000.0}) {
    REQUIRE(pl.viscosity(gd, 500.0, 1e6) == Catch::Approx(K * std::pow(gd, n - 1.0)).epsilon(1e-12));
  }
  REQUIRE(pl.density(500.0, 0.0) == Catch::Approx(rho).epsilon(1e-12));
  REQUIRE(pl.density(500.0, 5e7) == Catch::Approx(rho).epsilon(1e-10));
  REQUIRE(pl.cp(450.0) == Catch::Approx(cp_val).epsilon(1e-12));
  REQUIRE(pl.thermal_conductivity(450.0) == Catch::Approx(k_val).epsilon(1e-12));

  // Newtonian limit (n == 1) exact even at shear_rate == 0
  const PolymerMaterial newt = make_power_law_fluid(120.0, 1.0, 1000.0, 2000.0, 0.2);
  REQUIRE(newt.viscosity(0.0, 500.0, 0.0) == Catch::Approx(120.0).epsilon(1e-12));
  REQUIRE(newt.viscosity(1000.0, 500.0, 0.0) == Catch::Approx(120.0).epsilon(1e-12));
}

TEST_CASE("2-Domain Tait pvT exact analytical derivatives (psi & beta)", "[materials][tier1]") {
  const PolymerMaterial abs = make_generic_abs();
  const PolymerMaterial pp = make_generic_pp();

  auto check_derivatives = [](const PolymerMaterial& m, Real T, Real p) {
    const Real v = m.specific_volume(T, p);
    const Real rho = m.density(T, p);
    REQUIRE(v > 0.0);
    REQUIRE(rho == Catch::Approx(1.0 / v).epsilon(1e-12));

    // Compressibility psi = (drho/dp)_T via central finite differences
    const Real dp = 100.0;  // Pa
    const Real drho_dp_fd = (m.density(T, p + dp) - m.density(T, p - dp)) / (2.0 * dp);
    const Real psi = m.compressibility_drho_dp(T, p);
    REQUIRE(psi > 0.0);
    REQUIRE(psi == Catch::Approx(drho_dp_fd).epsilon(1e-7));

    // Thermal expansion beta = (1/v)*(dv/dT)_p via central finite differences
    const Real dT = 1e-3;  // K
    const Real dv_dT_fd = (m.specific_volume(T + dT, p) - m.specific_volume(T - dT, p)) / (2.0 * dT);
    const Real beta_fd = dv_dT_fd / v;
    const Real beta = m.thermal_expansion_beta(T, p);
    REQUIRE(beta == Catch::Approx(beta_fd).epsilon(1e-7));
  };

  // Amorphous ABS: solid & melt at low and high pressures
  check_derivatives(abs, 320.0, 1.0e6);
  check_derivatives(abs, 320.0, 6.0e7);
  check_derivatives(abs, 513.15, 1.0e6);
  check_derivatives(abs, 513.15, 8.0e7);

  // Semi-crystalline PP (with b7, b8, b9 > 0): solid & melt
  check_derivatives(pp, 340.0, 1.0e6);
  check_derivatives(pp, 390.0, 5.0e7);
  check_derivatives(pp, 493.15, 1.0e6);
  check_derivatives(pp, 493.15, 8.0e7);

  // Positive bulk modulus: specific volume decreases strictly with pressure
  REQUIRE(pp.specific_volume(493.15, 1.0e8) < pp.specific_volume(493.15, 0.0));
  REQUIRE(pp.specific_volume(340.0, 1.0e8) < pp.specific_volume(340.0, 0.0));
}

TEST_CASE("ThermalTable piecewise-linear interpolation and clamping", "[materials][tier1]") {
  const PolymerMaterial abs = make_generic_abs();
  REQUIRE(abs.cp(250.0) == Catch::Approx(1400.0).epsilon(1e-12));  // clamped below min
  REQUIRE(abs.cp(300.0) == Catch::Approx(1400.0).epsilon(1e-12));
  REQUIRE(abs.cp(373.15) == Catch::Approx(1850.0).epsilon(1e-12));
  const Real T_mid = 0.5 * (300.0 + 373.15);
  REQUIRE(abs.cp(T_mid) == Catch::Approx(0.5 * (1400.0 + 1850.0)).epsilon(1e-12));
  REQUIRE(abs.cp(650.0) == Catch::Approx(2250.0).epsilon(1e-12));  // clamped above max

  REQUIRE(abs.thermal_conductivity(250.0) == Catch::Approx(0.18).epsilon(1e-12));
  REQUIRE(abs.thermal_conductivity(350.0) == Catch::Approx(0.185).epsilon(1e-12));
  REQUIRE(abs.thermal_conductivity(700.0) == Catch::Approx(0.17).epsilon(1e-12));
}

TEST_CASE("OPMS v1 JSON loader loads all 5 starter resins and matches factories", "[materials][tier1]") {
  const auto resins_dir = find_resins_dir();

  const PolymerMaterial abs_json = load_opms_json((resins_dir / "generic_abs.json").string());
  const PolymerMaterial abs_ref = make_generic_abs();
  REQUIRE(abs_json.viscosity(500.0, 513.15, 2e7) ==
          Catch::Approx(abs_ref.viscosity(500.0, 513.15, 2e7)).epsilon(1e-12));
  REQUIRE(abs_json.density(513.15, 2e7) == Catch::Approx(abs_ref.density(513.15, 2e7)).epsilon(1e-12));
  REQUIRE(abs_json.cp(420.0) == Catch::Approx(abs_ref.cp(420.0)).epsilon(1e-12));
  REQUIRE(abs_json.thermal_conductivity(420.0) ==
          Catch::Approx(abs_ref.thermal_conductivity(420.0)).epsilon(1e-12));

  const PolymerMaterial pp_json = load_opms_json((resins_dir / "generic_pp.json").string());
  const PolymerMaterial pp_ref = make_generic_pp();
  REQUIRE(pp_json.viscosity(500.0, 493.15, 2e7) ==
          Catch::Approx(pp_ref.viscosity(500.0, 493.15, 2e7)).epsilon(1e-12));
  REQUIRE(pp_json.density(350.0, 2e7) == Catch::Approx(pp_ref.density(350.0, 2e7)).epsilon(1e-12));

  const PolymerMaterial pc = load_opms_json((resins_dir / "generic_pc.json").string());
  REQUIRE(pc.density(298.15, 0.0) == Catch::Approx(1200.0).margin(15.0));
  REQUIRE(pc.viscosity(1000.0, 573.15, 0.0) > 50.0);

  const PolymerMaterial pa66 = load_opms_json((resins_dir / "generic_pa66_gf30.json").string());
  REQUIRE(pa66.density(298.15, 0.0) == Catch::Approx(1354.0).margin(15.0));
  REQUIRE(pa66.T_melt_ref == Catch::Approx(565.65).epsilon(1e-6));

  // Thermoset Epoxy EMC with Castro-Macosko reactive viscosity
  const PolymerMaterial emc = load_opms_json((resins_dir / "generic_epoxy_emc.json").string());
  REQUIRE(emc.use_castro_macosko);
  const Real eta_a0 = emc.viscosity(100.0, 448.15, 0.0, 0.0);
  const Real eta_a15 = emc.viscosity(100.0, 448.15, 0.0, 0.15);
  const Real eta_a30 = emc.viscosity(100.0, 448.15, 0.0, 0.30);
  const Real eta_gel = emc.viscosity(100.0, 448.15, 0.0, 0.35);
  REQUIRE(eta_a0 > 0.0);
  REQUIRE(eta_a15 > eta_a0);
  REQUIRE(eta_a30 > eta_a15);
  REQUIRE(eta_gel == Catch::Approx(emc.castro_macosko.eta_max));
  // Shear-thinning for EMC at alpha = 0.1
  REQUIRE(emc.viscosity(1000.0, 448.15, 0.0, 0.1) < emc.viscosity(1.0, 448.15, 0.0, 0.1));

  // Error handling on nonexistent file
  REQUIRE_THROWS_AS(load_opms_json("/nonexistent/path/bad.json"), std::runtime_error);
}

TEST_CASE("Kokkos parallel_for device evaluation of PolymerMaterial", "[materials][kokkos][tier1]") {
  const PolymerMaterial mat = make_generic_pp();
  constexpr int N = 256;
  View1D<Real> eta_v("eta", N);
  View1D<Real> rho_v("rho", N);
  View1D<Real> psi_v("psi", N);

  Kokkos::parallel_for(
      "eval_opms_batch", Kokkos::RangePolicy<ExecSpace>(0, N), KOKKOS_LAMBDA(const int i) {
        const Real T = 430.0 + 0.3 * static_cast<Real>(i);
        const Real p = 1.0e5 * static_cast<Real>(i);
        const Real gd = 1.0 + 10.0 * static_cast<Real>(i);
        eta_v(i) = mat.viscosity(gd, T, p);
        rho_v(i) = mat.density(T, p);
        psi_v(i) = mat.compressibility_drho_dp(T, p);
      });
  Kokkos::fence();

  auto eta_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), eta_v);
  auto rho_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), rho_v);
  auto psi_h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), psi_v);

  for (int i = 0; i < N; ++i) {
    REQUIRE(std::isfinite(eta_h(i)));
    REQUIRE(eta_h(i) > 0.0);
    REQUIRE(rho_h(i) > 600.0);
    REQUIRE(rho_h(i) < 1200.0);
    REQUIRE(psi_h(i) > 0.0);
  }
}
