#include <openmold/fibers/micromechanics.hpp>
#include <openmold/fibers/orientation_solver.hpp>
#include <openmold/mesh/blm_generators.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

using Catch::Approx;
using namespace openmold;
using namespace openmold::fibers;

namespace {

constexpr Real kPi = 3.14159265358979323846;

Mat3 simple_shear_grad(Real gdot) {
  Mat3 L{};
  L(0, 1) = gdot;  // u_x = gdot * y
  return L;
}

Mat3 planar_elongation_grad(Real edot) {
  Mat3 L{};
  L(0, 0) = edot;
  L(1, 1) = -edot;
  return L;
}

}  // namespace

TEST_CASE("SymTensor2 eigendecomposition and physical realizability projection", "[phase4][fibers]") {
  // General 3D symmetric tensor with distinct eigenvalues and off-diagonals.
  const SymTensor2 A{0.55, 0.30, 0.15, 0.12, -0.08, 0.05};
  const EigenSystem3 es = A.eigendecompose();

  // Descending order
  REQUIRE(es.lambda[0] >= es.lambda[1]);
  REQUIRE(es.lambda[1] >= es.lambda[2]);
  REQUIRE(es.lambda[0] + es.lambda[1] + es.lambda[2] == Approx(A.trace()).margin(1e-14));

  // Orthonormal right-handed eigenvectors
  for (int i = 0; i < 3; ++i) {
    const Vec3 ei = es.eigenvector(i);
    REQUIRE(norm(ei) == Approx(1.0).margin(1e-14));
    for (int j = i + 1; j < 3; ++j) {
      REQUIRE(dot(ei, es.eigenvector(j)) == Approx(0.0).margin(1e-14));
    }
  }
  REQUIRE(dot(es.eigenvector(0), cross(es.eigenvector(1), es.eigenvector(2))) ==
          Approx(1.0).margin(1e-14));

  // Exact spectral reconstruction A == sum_k lambda_k e_k (x) e_k
  SymTensor2 recon = SymTensor2::zero();
  for (int k = 0; k < 3; ++k) {
    const Vec3 e = es.eigenvector(k);
    recon += es.lambda[k] * SymTensor2{e.x * e.x, e.y * e.y, e.z * e.z,
                                       e.x * e.y, e.x * e.z, e.y * e.z};
  }
  REQUIRE((A - recon).frobenius_norm() < 1e-14);

  // Degenerate isotropic and uniaxial tensors
  const EigenSystem3 es_iso = SymTensor2::isotropic().eigendecompose();
  for (int k = 0; k < 3; ++k) REQUIRE(es_iso.lambda[k] == Approx(1.0 / 3.0).margin(1e-14));

  const SymTensor2 uni = SymTensor2::from_direction(Vec3{1.0, 2.0, -1.0});
  const EigenSystem3 es_uni = uni.eigendecompose();
  REQUIRE(es_uni.lambda[0] == Approx(1.0).margin(1e-14));
  REQUIRE(es_uni.lambda[1] == Approx(0.0).margin(1e-14));
  REQUIRE(es_uni.lambda[2] == Approx(0.0).margin(1e-14));

  // Realizability projection on unphysical tensor (negative eigenvalue + trace != 1)
  const SymTensor2 bad{1.15, 0.10, -0.15, 0.08, -0.04, 0.02};
  REQUIRE_FALSE(bad.is_realizable(1e-10));
  const SymTensor2 proj = bad.project_realizable();
  REQUIRE(proj.trace() == Approx(1.0).margin(1e-14));
  const EigenSystem3 es_proj = proj.eigendecompose();
  REQUIRE(es_proj.lambda[2] >= -1e-15);
  REQUIRE(es_proj.lambda[0] <= 1.0 + 1e-15);
  REQUIRE(proj.is_realizable(1e-12));

  // Already realizable tensor is invariant under projection
  const SymTensor2 proj2 = proj.project_realizable();
  REQUIRE((proj2 - proj).frobenius_norm() < 1e-14);
}

TEST_CASE("4th-order Hybrid and IBOF closures symmetry, normalization, and PSD", "[phase4][fibers]") {
  // 1. Exact 3D isotropic limit A = (1/3)I -> A_{ijkl} = (1/15)(d_ij d_kl + d_ik d_jl + d_il d_jk)
  const SymTensor2 A_iso = SymTensor2::isotropic();
  for (ClosureModel cm : {ClosureModel::Linear, ClosureModel::Hybrid, ClosureModel::IBOF}) {
    const SymTensor4 A4 = compute_closure(A_iso, cm);
    REQUIRE(A4(0, 0, 0, 0) == Approx(0.2).margin(1e-14));
    REQUIRE(A4(0, 0, 1, 1) == Approx(1.0 / 15.0).margin(1e-14));
    REQUIRE(A4(0, 1, 0, 1) == Approx(1.0 / 15.0).margin(1e-14));
    REQUIRE(A4(0, 0, 0, 1) == Approx(0.0).margin(1e-14));
    REQUIRE((A4.trace_contract() - A_iso).frobenius_norm() < 1e-14);
    REQUIRE(A4.min_mandel_eigenvalue() >= -1e-14);
  }

  // 2. Exact uniaxial limit A = diag(1, 0, 0) -> A_{1111} = 1, all others = 0
  const SymTensor2 A_uni{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (ClosureModel cm : {ClosureModel::Quadratic, ClosureModel::Hybrid, ClosureModel::IBOF}) {
    const SymTensor4 A4 = compute_closure(A_uni, cm);
    REQUIRE(A4(0, 0, 0, 0) == Approx(1.0).margin(1e-13));
    REQUIRE(A4(1, 1, 1, 1) == Approx(0.0).margin(1e-13));
    REQUIRE(A4(0, 0, 1, 1) == Approx(0.0).margin(1e-13));
    REQUIRE(A4(0, 1, 0, 1) == Approx(0.0).margin(1e-13));
    REQUIRE((A4.trace_contract() - A_uni).frobenius_norm() < 1e-13);
    REQUIRE(A4.min_mandel_eigenvalue() >= -1e-13);
  }

  // 3. Exact planar isotropic limit A = diag(0.5, 0.5, 0) for IBOF: A1111 = 3/8, A1122 = 1/8
  const SymTensor2 A_planar{0.5, 0.5, 0.0, 0.0, 0.0, 0.0};
  const SymTensor4 A4_p = closure_ibof(A_planar);
  REQUIRE(A4_p(0, 0, 0, 0) == Approx(0.375).margin(1e-13));
  REQUIRE(A4_p(1, 1, 1, 1) == Approx(0.375).margin(1e-13));
  REQUIRE(A4_p(0, 0, 1, 1) == Approx(0.125).margin(1e-13));
  REQUIRE(A4_p(0, 1, 0, 1) == Approx(0.125).margin(1e-13));
  REQUIRE(A4_p(2, 2, 2, 2) == Approx(0.0).margin(1e-13));
  REQUIRE(A4_p(0, 0, 2, 2) == Approx(0.0).margin(1e-13));

  // 4. Sweep the ENTIRE realizable eigenvalue triangle for IBOF:
  //    total symmetry, exact trace contraction, fast contraction consistency, and strict PSD!
  const SymTensor2 D_test{1.2, -0.7, -0.5, 0.8, -0.3, 0.4};
  Real min_psd = 1.0;
  Real max_sym_err = 0.0;
  Real max_norm_err = 0.0;
  Real max_contract_err = 0.0;

  for (int i = 0; i <= 25; ++i) {
    for (int j = 0; j <= 25 - i; ++j) {
      const Real l1 = static_cast<Real>(i) / 25.0;
      const Real l2 = static_cast<Real>(j) / 25.0;
      const Real l3 = std::max(0.0, 1.0 - l1 - l2);
      if (l1 < l2 - 1e-12 || l2 < l3 - 1e-12) continue;

      // Also test rotated non-diagonal orientation tensors!
      const Real c = std::cos(0.4), s = std::sin(0.4);
      SymTensor2 A_rot{
          c * c * l1 + s * s * l2,
          s * s * l1 + c * c * l2,
          l3,
          c * s * (l1 - l2),
          0.0,
          0.0,
      };
      A_rot = A_rot.project_realizable();

      const SymTensor4 A4 = closure_ibof(A_rot);
      max_sym_err = std::max(max_sym_err, A4.max_total_symmetry_error());
      max_norm_err = std::max(max_norm_err, (A4.trace_contract() - A_rot).frobenius_norm());
      min_psd = std::min(min_psd, A4.min_mandel_eigenvalue());

      const SymTensor2 c_full = A4.contract(D_test);
      const SymTensor2 c_fast = contract_closure(A_rot, D_test, ClosureModel::IBOF);
      max_contract_err = std::max(max_contract_err, (c_full - c_fast).frobenius_norm());
    }
  }

  REQUIRE(max_sym_err < 1e-14);
  REQUIRE(max_norm_err < 1e-13);
  REQUIRE(max_contract_err < 1e-13);
  REQUIRE(min_psd >= -1e-12);
}

TEST_CASE("Exact Jeffery orbit periodic solution (C_I = 0) in simple shear", "[phase4][fibers][vv]") {
  // Single fiber (uniaxial A = p (x) p) in simple shear u_x = gdot * y:
  // Exact analytical Jeffery orbit for angle theta(t) from x-axis in the x-y plane:
  //   tan(theta(t)) = (1 / a_r) * tan(phi_0 - gdot * t / (a_r + 1 / a_r))
  //   where phi_0 = atan(a_r * tan(theta_0))
  // Tensor period: T = pi * (a_r + 1 / a_r) / gdot.
  const Real gdot = 2.5;
  const Real ar = 5.0;
  const Real T_period = kPi * (ar + 1.0 / ar) / gdot;
  const Mat3 grad_u = simple_shear_grad(gdot);

  const Real theta0 = kPi / 3.0;  // 60 degrees from flow direction
  const Real phi0 = std::atan(ar * std::tan(theta0));
  const SymTensor2 A0 = SymTensor2::from_direction(Vec3{std::cos(theta0), std::sin(theta0), 0.0});

  for (ClosureModel cm : {ClosureModel::Hybrid, ClosureModel::IBOF}) {
    OrientationParams params;
    params.model = OrientationModel::Jeffery;
    params.closure = cm;
    params.aspect_ratio = ar;
    params.ci = 0.0;

    SymTensor2 A = A0;
    const int n_steps = 200;
    const Real dt = T_period / static_cast<Real>(n_steps);
    Real max_err = 0.0;

    for (int step = 1; step <= n_steps; ++step) {
      A = evolve_orientation_ode(A, grad_u, dt, params, 2);
      const Real t = static_cast<Real>(step) * dt;

      // Exact analytical Jeffery angle
      const Real phase = phi0 - gdot * t / (ar + 1.0 / ar);
      const Real px = ar * std::cos(phase);
      const Real py = std::sin(phase);
      const SymTensor2 A_exact = SymTensor2::from_direction(Vec3{px, py, 0.0});

      max_err = std::max(max_err, std::abs(A.a11 - A_exact.a11));
      max_err = std::max(max_err, std::abs(A.a22 - A_exact.a22));
      max_err = std::max(max_err, std::abs(A.a12 - A_exact.a12));
      max_err = std::max(max_err, std::abs(A.a33 - A_exact.a33));

      // Strict realizability at every step
      REQUIRE(std::abs(A.trace() - 1.0) < 1e-10);
      REQUIRE(A.eigendecompose().lambda[2] >= -1e-12);
    }

    // Acceptance criterion: < 0.5% error over a full tumbling period!
    REQUIRE(max_err < 5e-3);
    // Exact periodic return after T_period
    REQUIRE((A - A0).frobenius_norm() < 5e-3);
  }
}

TEST_CASE("Folgar-Tucker, RSC, and ARD-RSC in simple shear and planar elongation", "[phase4][fibers][vv]") {
  const Real gdot = 10.0;
  const Mat3 grad_shear = simple_shear_grad(gdot);
  const Mat3 grad_elong = planar_elongation_grad(5.0);

  OrientationParams ft_params;
  ft_params.model = OrientationModel::FolgarTucker;
  ft_params.closure = ClosureModel::IBOF;
  ft_params.aspect_ratio = 20.0;
  ft_params.ci = 0.01;

  // 1. RSC with kappa = 1.0 MUST identically match Folgar-Tucker!
  OrientationParams rsc1_params = ft_params;
  rsc1_params.model = OrientationModel::RSC;
  rsc1_params.kappa = 1.0;

  const SymTensor2 A_ft_early = evolve_orientation_ode(SymTensor2::isotropic(), grad_shear, 0.5, ft_params);
  const SymTensor2 A_rsc1_early = evolve_orientation_ode(SymTensor2::isotropic(), grad_shear, 0.5, rsc1_params);
  REQUIRE((A_ft_early - A_rsc1_early).frobenius_norm() < 1e-12);

  // 2. RSC with kappa = 0.1 slows transient growth but reaches the EXACT SAME steady state!
  OrientationParams rsc_slow = ft_params;
  rsc_slow.model = OrientationModel::RSC;
  rsc_slow.kappa = 0.1;

  // At early shear strain gamma = gdot * t = 5.0: RSC is significantly less aligned than FT.
  const SymTensor2 A_rsc_early = evolve_orientation_ode(SymTensor2::isotropic(), grad_shear, 0.5, rsc_slow);
  REQUIRE(A_ft_early.a11 > A_rsc_early.a11 + 0.10);
  REQUIRE(std::abs(A_rsc_early.trace() - 1.0) < 1e-10);
  REQUIRE(A_rsc_early.eigendecompose().lambda[2] >= 0.0);

  // At large shear strain: both converge to identical steady state!
  SymTensor2 A_ft_ss = SymTensor2::isotropic();
  SymTensor2 A_rsc_ss = SymTensor2::isotropic();
  for (int i = 0; i < 40; ++i) {
    A_ft_ss = evolve_orientation_ode(A_ft_ss, grad_shear, 0.5, ft_params);
    A_rsc_ss = evolve_orientation_ode(A_rsc_ss, grad_shear, 2.5, rsc_slow);
  }
  REQUIRE(A_ft_ss.a11 > 0.72);
  REQUIRE(A_ft_ss.a11 < 0.90);
  REQUIRE(A_ft_ss.a12 > 0.0);
  REQUIRE((A_ft_ss - A_rsc_ss).frobenius_norm() < 5e-3);
  REQUIRE(std::abs(A_ft_ss.trace() - 1.0) < 1e-10);
  REQUIRE(A_ft_ss.eigendecompose().lambda[2] >= 0.0);
  REQUIRE(std::abs(A_rsc_ss.trace() - 1.0) < 1e-10);
  REQUIRE(A_rsc_ss.eigendecompose().lambda[2] >= 0.0);

  // 3. ARD-RSC reduces identically to RSC when b1 = C_I, b2..b5 = 0.
  OrientationParams ard_iso = rsc_slow;
  ard_iso.model = OrientationModel::ARD_RSC;
  ard_iso.ard = ARDParams{ft_params.ci, 0.0, 0.0, 0.0, 0.0};
  const SymTensor2 A_ard_iso = evolve_orientation_ode(SymTensor2::isotropic(), grad_shear, 0.5, ard_iso);
  REQUIRE((A_ard_iso - A_rsc_early).frobenius_norm() < 1e-12);

  // Non-trivial Phelps-Tucker ARD parameters produce distinct anisotropic steady state & remain realizable.
  OrientationParams ard_aniso = rsc_slow;
  ard_aniso.model = OrientationModel::ARD_RSC;
  ard_aniso.kappa = 0.2;
  ard_aniso.ard = ARDParams{0.008, 0.015, -0.005, 0.004, 0.01};
  SymTensor2 A_ard = SymTensor2::isotropic();
  for (int i = 0; i < 25; ++i) {
    A_ard = evolve_orientation_ode(A_ard, grad_shear, 1.0, ard_aniso);
    REQUIRE(std::abs(A_ard.trace() - 1.0) < 1e-10);
    REQUIRE(A_ard.eigendecompose().lambda[2] >= 0.0);
  }
  REQUIRE(A_ard.a11 > 0.55);
  REQUIRE((A_ard - A_ft_ss).frobenius_norm() > 1e-2);

  // 4. Planar elongation (du_x/dx = +edot, du_y/dy = -edot, du_z/dz = 0):
  //    Fibers align strongly along stretching axis x; off-diagonals vanish by symmetry.
  SymTensor2 A_elong = evolve_orientation_ode(SymTensor2::isotropic(), grad_elong, 2.0, ft_params);
  REQUIRE(A_elong.a11 > 0.85);
  REQUIRE(A_elong.a22 < A_elong.a33);
  REQUIRE(std::abs(A_elong.a12) < 1e-12);
  REQUIRE(std::abs(A_elong.a13) < 1e-12);
  REQUIRE(std::abs(A_elong.a23) < 1e-12);
  REQUIRE(std::abs(A_elong.trace() - 1.0) < 1e-10);
  REQUIRE(A_elong.eigendecompose().lambda[2] >= 0.0);
}

TEST_CASE("Phelps-Tucker fiber length attrition ODE and discrete FLD mass conservation", "[phase4][fibers]") {
  FiberLengthParams lp;
  lp.initial_length = 3.0e-3;   // 3 mm long glass fiber
  lp.fiber_diameter = 1.3e-5;   // 13 um
  lp.fiber_modulus = 7.2e10;    // 72 GPa
  lp.drag_coeff = 1.0;
  lp.breakage_coeff = 0.02;

  const Real eta = 150.0;       // Pa*s
  const Real gdot = 500.0;      // 1/s
  const Real L_eq = lp.unbreakable_length(eta, gdot);

  // Physical sanity: L_eq is in realistic sub-millimeter range (0.3 mm - 1.5 mm)
  REQUIRE(L_eq > 2.0e-4);
  REQUIRE(L_eq < 2.0e-3);
  REQUIRE(L_eq < lp.initial_length);

  // Zero breakage below equilibrium length or at zero shear
  REQUIRE(lp.breakage_rate(0.8 * L_eq, eta, gdot) == 0.0);
  REQUIRE(lp.breakage_rate(lp.initial_length, eta, 0.0) == 0.0);
  REQUIRE(evolve_length_ode(0.8 * L_eq, eta, gdot, 1.0, lp) == Approx(0.8 * L_eq).margin(1e-15));

  // Monotonic decay toward L_eq without ever dropping below L_eq
  Real L = lp.initial_length;
  for (int i = 0; i < 20; ++i) {
    const Real L_next = evolve_length_ode(L, eta, gdot, 0.05, lp);
    REQUIRE(L_next <= L);
    REQUIRE(L_next >= L_eq - 1e-12);
    L = L_next;
  }
  REQUIRE(L < 0.7 * lp.initial_length);
  REQUIRE(L >= L_eq - 1e-12);

  // Discrete population balance FLD conserves total fiber length sum_i N_i L_i!
  FiberLengthDistribution fld;
  const int n_bins = 30;
  fld.lengths.resize(n_bins);
  fld.counts.assign(n_bins, 0.0);
  for (int i = 0; i < n_bins; ++i) {
    fld.lengths[i] = 1.0e-4 + static_cast<Real>(i) * 1.0e-4;  // 0.1 mm .. 3.0 mm
  }
  fld.counts[n_bins - 1] = 1000.0;  // All fibers initially 3.0 mm

  const Real total_len_0 = fld.total_fiber_length();
  const Real Ln_0 = fld.number_average();
  evolve_length_distribution(fld, eta, gdot, 0.5, lp, 50);
  const Real total_len_1 = fld.total_fiber_length();
  const Real Ln_1 = fld.number_average();
  const Real Lw_1 = fld.weight_average();

  REQUIRE(total_len_1 == Approx(total_len_0).epsilon(1e-10));
  REQUIRE(Ln_1 < Ln_0);
  REQUIRE(Lw_1 >= Ln_1);
}

TEST_CASE("Eshelby tensor, Mori-Tanaka micromechanics, bounds, and Advani-Tucker averaging", "[phase4][fibers][vv]") {
  const MatrixProperties mat{2.8e9, 0.39, 8.5e-5};  // PA66 matrix
  const FiberProperties gf =
      FiberProperties::isotropic_glass(7.2e10, 0.22, 5.0e-6, 25.0, 0.18);  // ~30 wt% glass fiber

  // 1. Exact Eshelby tensor analytical limits: sphere (a_r = 1) & infinite cylinder (a_r -> inf)
  const EshelbyTensor E_sph = eshelby_spheroid(1.0, mat.nu);
  REQUIRE(E_sph(0, 0, 0, 0) == Approx((7.0 - 5.0 * mat.nu) / (15.0 * (1.0 - mat.nu))).epsilon(1e-12));
  REQUIRE(E_sph(0, 0, 1, 1) == Approx((5.0 * mat.nu - 1.0) / (15.0 * (1.0 - mat.nu))).epsilon(1e-12));
  REQUIRE(E_sph(0, 1, 0, 1) == Approx((4.0 - 5.0 * mat.nu) / (15.0 * (1.0 - mat.nu))).epsilon(1e-12));

  const EshelbyTensor E_cyl = eshelby_spheroid(1e6, mat.nu);
  REQUIRE(E_cyl(0, 0, 0, 0) == Approx(0.0).margin(1e-12));
  REQUIRE(E_cyl(0, 0, 1, 1) == Approx(0.0).margin(1e-12));
  REQUIRE(E_cyl(1, 1, 0, 0) == Approx(mat.nu / (2.0 * (1.0 - mat.nu))).epsilon(1e-12));
  REQUIRE(E_cyl(1, 1, 1, 1) == Approx((5.0 - 4.0 * mat.nu) / (8.0 * (1.0 - mat.nu))).epsilon(1e-12));
  REQUIRE(E_cyl(1, 1, 2, 2) == Approx((4.0 * mat.nu - 1.0) / (8.0 * (1.0 - mat.nu))).epsilon(1e-12));
  REQUIRE(E_cyl(1, 2, 1, 2) == Approx((3.0 - 4.0 * mat.nu) / (8.0 * (1.0 - mat.nu))).epsilon(1e-12));
  REQUIRE(E_cyl(0, 1, 0, 1) == Approx(0.25).epsilon(1e-12));

  // Smooth continuity of prolate spheroid at a_r = 1000 approaching cylinder
  const EshelbyTensor E_long = eshelby_spheroid(1000.0, mat.nu);
  REQUIRE(E_long(0, 1, 0, 1) == Approx(0.25).epsilon(1e-3));
  REQUIRE(E_long(1, 1, 1, 1) == Approx(E_cyl(1, 1, 1, 1)).epsilon(1e-3));

  // 2. Exact recovery of isotropic matrix at v_f = 0 (and fiber at v_f = 1)
  FiberProperties gf_zero = gf;
  gf_zero.volume_fraction = 0.0;
  const EffectiveProperties eff_zero = homogenize(mat, gf_zero, SymTensor2::isotropic());
  const StiffnessMatrix6x6 C_mat = isotropic_stiffness(mat.E, mat.nu);
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) {
      REQUIRE(eff_zero.C_eff(i, j) == Approx(C_mat(i, j)).margin(1e-6));
    }
  }
  REQUIRE(eff_zero.alpha_eff[0] == Approx(mat.alpha).epsilon(1e-12));
  REQUIRE(eff_zero.alpha_eff[1] == Approx(mat.alpha).epsilon(1e-12));
  REQUIRE(eff_zero.alpha_eff[2] == Approx(mat.alpha).epsilon(1e-12));
  REQUIRE(std::abs(eff_zero.alpha_eff[3]) < 1e-14);
  REQUIRE(std::abs(eff_zero.alpha_eff[4]) < 1e-14);
  REQUIRE(std::abs(eff_zero.alpha_eff[5]) < 1e-14);

  // 3. Spherical inclusions (a_r = 1) MUST match Hashin-Shtrikman LOWER bound identically!
  FiberProperties sphere_inc = gf;
  sphere_inc.aspect_ratio = 1.0;
  const UnidirectionalProperties ud_sph = mori_tanaka_unidirectional(mat, sphere_inc);
  const ElasticBounds bounds = compute_isotropic_bounds(mat, gf);
  const Real K_sph = (ud_sph.C_ud(0, 0) + 2.0 * ud_sph.C_ud(0, 1)) / 3.0;
  const Real G_sph = ud_sph.C_ud(5, 5);
  REQUIRE(K_sph == Approx(bounds.K_hs_lower).epsilon(1e-10));
  REQUIRE(G_sph == Approx(bounds.G_hs_lower).epsilon(1e-10));

  // 4. Infinite cylinder (a_r -> inf) MUST match Hashin-Rosen composite cylinder G12!
  FiberProperties cyl_inc = gf;
  cyl_inc.aspect_ratio = 1e6;
  const UnidirectionalProperties ud_cyl = mori_tanaka_unidirectional(mat, cyl_inc);
  const Real Gm = mat.E / (2.0 * (1.0 + mat.nu));
  const Real Gf = gf.G12;
  const Real vf = gf.volume_fraction;
  const Real G12_hashin_rosen =
      Gm * ((1.0 + vf) * Gf + (1.0 - vf) * Gm) / ((1.0 - vf) * Gf + (1.0 + vf) * Gm);
  REQUIRE(ud_cyl.G12 == Approx(G12_hashin_rosen).epsilon(1e-10));

  // 5. Aligned fibers A = diag(1, 0, 0) -> exact transverse isotropy about axis 1
  const SymTensor2 A_x{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const EffectiveProperties eff_x = homogenize(mat, gf, A_x, ClosureModel::IBOF);
  const UnidirectionalProperties ud = mori_tanaka_unidirectional(mat, gf);
  REQUIRE(eff_x.C_eff.is_positive_definite());
  REQUIRE(eff_x.C_eff.max_symmetry_error() < 1e-10);
  REQUIRE(eff_x.C_eff(0, 0) == Approx(ud.C_ud(0, 0)).epsilon(1e-12));
  REQUIRE(eff_x.C_eff(1, 1) == Approx(eff_x.C_eff(2, 2)).epsilon(1e-12));
  REQUIRE(eff_x.C_eff(0, 1) == Approx(eff_x.C_eff(0, 2)).epsilon(1e-12));
  REQUIRE(eff_x.C_eff(4, 4) == Approx(eff_x.C_eff(5, 5)).epsilon(1e-12));
  REQUIRE(eff_x.C_eff(3, 3) == Approx(0.5 * (eff_x.C_eff(1, 1) - eff_x.C_eff(1, 2))).epsilon(1e-12));
  REQUIRE(ud.E1 > 2.5 * ud.E2);  // Strong longitudinal reinforcement
  REQUIRE(eff_x.alpha_eff[0] == Approx(ud.alpha1).epsilon(1e-12));
  REQUIRE(eff_x.alpha_eff[1] == Approx(ud.alpha2).epsilon(1e-12));
  REQUIRE(eff_x.alpha_eff[2] == Approx(ud.alpha2).epsilon(1e-12));
  REQUIRE(ud.alpha1 < 0.5 * ud.alpha2);  // Fibers strongly constrain longitudinal thermal expansion
  REQUIRE(std::abs(eff_x.alpha_eff[3]) < 1e-14);
  REQUIRE(std::abs(eff_x.alpha_eff[4]) < 1e-14);
  REQUIRE(std::abs(eff_x.alpha_eff[5]) < 1e-14);

  // 6. 45-degree rotated aligned fiber -> exact frame-objective shear CTE gamma_xy = alpha1 - alpha2
  const SymTensor2 A_45 = SymTensor2::from_direction(Vec3{1.0, 1.0, 0.0});
  const EffectiveProperties eff_45 = homogenize(mat, gf, A_45, ClosureModel::IBOF);
  REQUIRE(eff_45.C_eff.is_positive_definite());
  REQUIRE(eff_45.alpha_eff[0] == Approx(0.5 * (ud.alpha1 + ud.alpha2)).epsilon(1e-11));
  REQUIRE(eff_45.alpha_eff[1] == Approx(0.5 * (ud.alpha1 + ud.alpha2)).epsilon(1e-11));
  REQUIRE(eff_45.alpha_eff[2] == Approx(ud.alpha2).epsilon(1e-11));
  REQUIRE(eff_45.alpha_eff[5] == Approx(ud.alpha1 - ud.alpha2).epsilon(1e-11));

  // 7. Random 3D isotropic A = (1/3)I -> exact isotropy & satisfies Hashin-Shtrikman / Voigt-Reuss bounds!
  const EffectiveProperties eff_iso = homogenize(mat, gf, SymTensor2::isotropic(), ClosureModel::IBOF);
  REQUIRE(eff_iso.C_eff.is_positive_definite());
  const Real c11 = eff_iso.C_eff(0, 0);
  const Real c12 = eff_iso.C_eff(0, 1);
  const Real mu_iso = eff_iso.C_eff(5, 5);
  REQUIRE(eff_iso.C_eff(1, 1) == Approx(c11).epsilon(1e-12));
  REQUIRE(eff_iso.C_eff(2, 2) == Approx(c11).epsilon(1e-12));
  REQUIRE(eff_iso.C_eff(0, 2) == Approx(c12).epsilon(1e-12));
  REQUIRE(eff_iso.C_eff(1, 2) == Approx(c12).epsilon(1e-12));
  REQUIRE(eff_iso.C_eff(3, 3) == Approx(mu_iso).epsilon(1e-12));
  REQUIRE(eff_iso.C_eff(4, 4) == Approx(mu_iso).epsilon(1e-12));
  REQUIRE(mu_iso == Approx(0.5 * (c11 - c12)).epsilon(1e-12));
  REQUIRE(eff_iso.alpha_eff[0] == Approx(eff_iso.alpha_eff[1]).epsilon(1e-12));
  REQUIRE(eff_iso.alpha_eff[0] == Approx(eff_iso.alpha_eff[2]).epsilon(1e-12));
  REQUIRE(std::abs(eff_iso.alpha_eff[3]) < 1e-14);
  REQUIRE(std::abs(eff_iso.alpha_eff[4]) < 1e-14);
  REQUIRE(std::abs(eff_iso.alpha_eff[5]) < 1e-14);

  const Real K_iso = (c11 + 2.0 * c12) / 3.0;
  REQUIRE(K_iso >= bounds.K_reuss);
  REQUIRE(K_iso >= bounds.K_hs_lower - 1e-6 * bounds.K_hs_lower);
  REQUIRE(K_iso <= bounds.K_hs_upper + 1e-6 * bounds.K_hs_upper);
  REQUIRE(K_iso <= bounds.K_voigt);

  REQUIRE(mu_iso >= bounds.G_reuss);
  REQUIRE(mu_iso >= bounds.G_hs_lower - 1e-6 * bounds.G_hs_lower);
  REQUIRE(mu_iso <= bounds.G_hs_upper + 1e-6 * bounds.G_hs_upper);
  REQUIRE(mu_iso <= bounds.G_voigt);

  // 8. Positive definiteness of C_eff across arbitrary realizable A for BOTH glass & high-contrast carbon fiber!
  const FiberProperties cf = FiberProperties::transversely_isotropic(
      2.3e11, 1.5e10, 2.4e10, 0.25, 0.30, -0.5e-6, 1.0e-5, 40.0, 0.25);

  for (int i = 0; i <= 10; ++i) {
    for (int j = 0; j <= 10 - i; ++j) {
      const Real l1 = static_cast<Real>(i) / 10.0;
      const Real l2 = static_cast<Real>(j) / 10.0;
      const Real l3 = std::max(0.0, 1.0 - l1 - l2);
      if (l1 < l2 - 1e-12 || l2 < l3 - 1e-12) continue;

      // Apply an arbitrary 3D rotation to test full 21-component anisotropic C_eff
      const Real a = 0.55, b = 0.35;
      const Vec3 e0{std::cos(a) * std::cos(b), std::sin(a) * std::cos(b), std::sin(b)};
      const Vec3 e1{-std::sin(a), std::cos(a), 0.0};
      const Vec3 e2 = cross(e0, e1);
      SymTensor2 A = SymTensor2::zero();
      const Vec3 es[3] = {e0, e1, e2};
      const Real ls[3] = {l1, l2, l3};
      for (int k = 0; k < 3; ++k) {
        A += ls[k] * SymTensor2{es[k].x * es[k].x, es[k].y * es[k].y, es[k].z * es[k].z,
                                es[k].x * es[k].y, es[k].x * es[k].z, es[k].y * es[k].z};
      }

      const EffectiveProperties eg = homogenize(mat, gf, A, ClosureModel::IBOF);
      const EffectiveProperties ec = homogenize(mat, cf, A, ClosureModel::IBOF);
      REQUIRE(eg.C_eff.is_positive_definite(1e7));
      REQUIRE(ec.C_eff.is_positive_definite(1e7));
      REQUIRE(eg.C_eff.max_symmetry_error() < 1e-6);
      REQUIRE(ec.C_eff.max_symmetry_error() < 1e-6);
    }
  }
}

TEST_CASE("3D thin-wall BLM slit flow shell-core-shell A_xx(z) profile", "[phase4][fibers][vv]") {
  // Thin-wall slit cavity [0, Lx] x [0, Ly] x [0, H] meshed with graded BLM prisms.
  const Real Lx = 0.04;   // 40 mm flow length
  const Real Ly = 0.008;  // 8 mm width
  const Real H = 0.002;   // 2 mm wall thickness (20:1 length-to-thickness ratio)
  const Real U_max = 0.25;  // 0.25 m/s centerline velocity

  mesh::HybridMesh mesh =
      mesh::make_thin_wall_blm_prism_mesh(16, 2, 4, 5, Lx, Ly, H, 1.25);

  const Index n_cells = mesh.num_cells();
  const auto& cx = mesh.host_cell_cx();
  const auto& cz = mesh.host_cell_cz();

  // Analytical laminar slit Poiseuille velocity profile:
  //   u_x(z) = U_max * (1 - (2*z/H - 1)^2),  du_x/dz = -(4 * U_max / H) * (2*z/H - 1)
  std::vector<Real> ux(n_cells, 0.0), uy(n_cells, 0.0), uz(n_cells, 0.0);
  std::vector<Real> visc(n_cells, 120.0);
  for (Index c = 0; c < n_cells; ++c) {
    const Real xi = 2.0 * cz[c] / H - 1.0;
    ux[c] = U_max * std::max(0.0, 1.0 - xi * xi);
  }

  OrientationParams params;
  params.model = OrientationModel::RSC;
  params.closure = ClosureModel::IBOF;
  params.aspect_ratio = 25.0;
  params.ci = 0.01;
  params.kappa = 0.2;
  params.enable_length_attrition = true;
  params.length_params.initial_length = 1.5e-3;
  params.length_params.fiber_diameter = 1.3e-5;
  params.length_params.breakage_coeff = 0.005;

  FiberOrientationSolver solver(mesh, params);

  FiberPatchBC inlet_bc;
  inlet_bc.type = FiberPatchBCType::Inlet;
  inlet_bc.inlet_A = SymTensor2::isotropic();
  inlet_bc.inlet_length = params.length_params.initial_length;

  FiberPatchBC outlet_bc;
  outlet_bc.type = FiberPatchBCType::Outlet;

  FiberPatchBC wall_bc;
  wall_bc.type = FiberPatchBCType::Wall;

  FiberPatchBC sym_bc;
  sym_bc.type = FiberPatchBCType::Symmetry;

  solver.set_patch_bc("x_min", inlet_bc);
  solver.set_patch_bc("x_max", outlet_bc);
  solver.set_patch_bc("z_min", wall_bc);
  solver.set_patch_bc("z_max", wall_bc);
  solver.set_patch_bc("y_min", sym_bc);
  solver.set_patch_bc("y_max", sym_bc);

  solver.initialize(SymTensor2::isotropic(), params.length_params.initial_length);

  // Verify WLSQ velocity gradient captures wall shear rate accurately on BLM prisms!
  std::vector<Mat3> grad_u;
  solver.compute_velocity_gradients(ux, uy, uz, grad_u);
  Real max_wall_gdot = 0.0;
  Real min_core_gdot = 1e30;
  for (Index c = 0; c < n_cells; ++c) {
    if (cx[c] < 0.25 * Lx || cx[c] > 0.75 * Lx) continue;
    const Real gd = grad_u[c].shear_rate();
    const Real z_norm = cz[c] / H;
    if (z_norm < 0.15 || z_norm > 0.85) max_wall_gdot = std::max(max_wall_gdot, gd);
    if (std::abs(z_norm - 0.5) < 0.1) min_core_gdot = std::min(min_core_gdot, gd);
  }
  const Real exact_wall_gdot = 4.0 * U_max / H;  // 500 1/s
  REQUIRE(max_wall_gdot > 0.75 * exact_wall_gdot);
  REQUIRE(min_core_gdot < 0.25 * exact_wall_gdot);

  // Advance ~3 slit residence times (Lx / U_max = 0.16 s -> T = 0.5 s)
  const Real dt = 0.025;
  for (int step = 0; step < 20; ++step) {
    solver.step(dt, ux, uy, uz, visc);
  }

  const auto tensors = solver.state().host_all_tensors();
  const auto lengths = solver.state().host_fiber_length();

  // Strict realizability in EVERY cell of the 3D BLM mesh!
  for (Index c = 0; c < n_cells; ++c) {
    REQUIRE(std::abs(tensors[c].trace() - 1.0) < 1e-10);
    REQUIRE(tensors[c].eigendecompose().lambda[2] >= -1e-12);
    REQUIRE(lengths[c] <= params.length_params.initial_length + 1e-12);
    REQUIRE(lengths[c] >= params.length_params.min_length);
  }

  // Group downstream section (x in [0.70*Lx, 0.90*Lx]) by z-layer to inspect A_xx(z)!
  std::map<int, std::vector<Real>> layer_axx;
  std::map<int, Real> layer_z;
  for (Index c = 0; c < n_cells; ++c) {
    if (cx[c] < 0.70 * Lx || cx[c] > 0.90 * Lx) continue;
    const int z_bin = static_cast<int>(std::round(cz[c] * 1e6));  // 1 um resolution
    layer_axx[z_bin].push_back(tensors[c].a11);
    layer_z[z_bin] = cz[c];
  }

  std::vector<std::pair<Real, Real>> profile;  // (z / H, avg A_xx)
  for (const auto& [bin, vals] : layer_axx) {
    Real avg = 0.0;
    for (Real v : vals) avg += v;
    avg /= static_cast<Real>(vals.size());
    profile.emplace_back(layer_z[bin] / H, avg);
  }
  REQUIRE(profile.size() >= 8);

  // Extract bottom shell, midplane core, and top shell A_xx
  Real bottom_shell_axx = 0.0;
  Real top_shell_axx = 0.0;
  Real core_axx = 1.0;
  for (const auto& [zn, axx] : profile) {
    if (zn < 0.30) bottom_shell_axx = std::max(bottom_shell_axx, axx);
    if (zn > 0.70) top_shell_axx = std::max(top_shell_axx, axx);
    if (zn > 0.40 && zn < 0.60) core_axx = std::min(core_axx, axx);
  }

  // Realistic shell-core-shell profile: high flow alignment in shells, low alignment in core!
  REQUIRE(bottom_shell_axx > 0.65);
  REQUIRE(top_shell_axx > 0.65);
  REQUIRE(core_axx < 0.50);
  REQUIRE(bottom_shell_axx - core_axx > 0.20);
  REQUIRE(top_shell_axx - core_axx > 0.20);
  // Symmetric slit flow -> bottom and top shell match closely
  REQUIRE(std::abs(bottom_shell_axx - top_shell_axx) < 0.02);

  // Homogenize the full 3D BLM field for FEM warpage input and verify shell vs core anisotropy!
  const MatrixProperties mat{2.8e9, 0.39, 8.5e-5};
  const FiberProperties gf = FiberProperties::isotropic_glass(7.2e10, 0.22, 5.0e-6, 25.0, 0.18);
  const auto eff_field = homogenize_field(mat, gf, solver.state(), ClosureModel::IBOF, true, 1.3e-5);
  REQUIRE(static_cast<Index>(eff_field.size()) == n_cells);

  Real max_shell_C11 = 0.0, min_core_C11 = 1e30;
  Real min_shell_alpha1 = 1.0, max_core_alpha1 = 0.0;
  for (Index c = 0; c < n_cells; ++c) {
    REQUIRE(eff_field[c].C_eff.is_positive_definite(1e7));
    if (cx[c] < 0.70 * Lx || cx[c] > 0.90 * Lx) continue;
    const Real zn = cz[c] / H;
    if (zn < 0.25 || zn > 0.75) {
      max_shell_C11 = std::max(max_shell_C11, eff_field[c].C_eff(0, 0));
      min_shell_alpha1 = std::min(min_shell_alpha1, eff_field[c].alpha_eff[0]);
    } else if (std::abs(zn - 0.5) < 0.1) {
      min_core_C11 = std::min(min_core_C11, eff_field[c].C_eff(0, 0));
      max_core_alpha1 = std::max(max_core_alpha1, eff_field[c].alpha_eff[0]);
    }
  }
  // Flow-aligned shell is stiffer and has lower thermal expansion along flow than core!
  REQUIRE(max_shell_C11 > min_core_C11);
  REQUIRE(min_shell_alpha1 < max_core_alpha1);
}
