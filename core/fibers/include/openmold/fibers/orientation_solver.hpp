#pragma once

#include <openmold/common/types.hpp>
#include <openmold/mesh/mesh.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace openmold::fibers {

/**
 * Exact 3x3 symmetric eigendecomposition result.
 * Eigenvalues are sorted in descending order: lambda[0] >= lambda[1] >= lambda[2].
 * Column k of vec (vec[0][k], vec[1][k], vec[2][k]) is the unit eigenvector for lambda[k],
 * forming a right-handed orthonormal frame (det(vec) == +1).
 */
struct EigenSystem3 {
  Real lambda[3]{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
  Real vec[3][3]{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

  KOKKOS_INLINE_FUNCTION Vec3 eigenvector(int k) const {
    return Vec3{vec[0][k], vec[1][k], vec[2][k]};
  }
};

/**
 * Symmetric 2nd-order 3D fiber orientation tensor A = <p (x) p>.
 * Physically realizable states satisfy: A = A^T, eigenvalues >= 0, trace(A) = 1.
 */
struct SymTensor2 {
  Real a11{1.0 / 3.0};
  Real a22{1.0 / 3.0};
  Real a33{1.0 / 3.0};
  Real a12{0.0};
  Real a13{0.0};
  Real a23{0.0};

  KOKKOS_INLINE_FUNCTION constexpr SymTensor2() = default;
  KOKKOS_INLINE_FUNCTION constexpr SymTensor2(
      Real c11, Real c22, Real c33, Real c12, Real c13, Real c23)
      : a11(c11), a22(c22), a33(c33), a12(c12), a13(c13), a23(c23) {}

  KOKKOS_INLINE_FUNCTION static constexpr SymTensor2 zero() {
    return SymTensor2{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  }
  KOKKOS_INLINE_FUNCTION static constexpr SymTensor2 identity() {
    return SymTensor2{1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
  }
  KOKKOS_INLINE_FUNCTION static constexpr SymTensor2 isotropic() {
    return SymTensor2{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0};
  }

  static SymTensor2 from_direction(const Vec3& p);

  KOKKOS_INLINE_FUNCTION Real operator()(int i, int j) const {
    if (i == j) {
      return (i == 0) ? a11 : ((i == 1) ? a22 : a33);
    }
    const int lo = (i < j) ? i : j;
    const int hi = (i < j) ? j : i;
    if (lo == 0 && hi == 1) return a12;
    if (lo == 0 && hi == 2) return a13;
    return a23;
  }

  KOKKOS_INLINE_FUNCTION void set(int i, int j, Real val) {
    if (i == j) {
      if (i == 0) a11 = val;
      else if (i == 1) a22 = val;
      else a33 = val;
      return;
    }
    const int lo = (i < j) ? i : j;
    const int hi = (i < j) ? j : i;
    if (lo == 0 && hi == 1) a12 = val;
    else if (lo == 0 && hi == 2) a13 = val;
    else a23 = val;
  }

  KOKKOS_INLINE_FUNCTION SymTensor2 operator+(const SymTensor2& o) const {
    return {a11 + o.a11, a22 + o.a22, a33 + o.a33, a12 + o.a12, a13 + o.a13, a23 + o.a23};
  }
  KOKKOS_INLINE_FUNCTION SymTensor2 operator-(const SymTensor2& o) const {
    return {a11 - o.a11, a22 - o.a22, a33 - o.a33, a12 - o.a12, a13 - o.a13, a23 - o.a23};
  }
  KOKKOS_INLINE_FUNCTION SymTensor2 operator-() const {
    return {-a11, -a22, -a33, -a12, -a13, -a23};
  }
  KOKKOS_INLINE_FUNCTION SymTensor2 operator*(Real s) const {
    return {a11 * s, a22 * s, a33 * s, a12 * s, a13 * s, a23 * s};
  }
  KOKKOS_INLINE_FUNCTION SymTensor2 operator/(Real s) const {
    const Real inv = 1.0 / s;
    return (*this) * inv;
  }
  KOKKOS_INLINE_FUNCTION SymTensor2& operator+=(const SymTensor2& o) {
    a11 += o.a11; a22 += o.a22; a33 += o.a33;
    a12 += o.a12; a13 += o.a13; a23 += o.a23;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION SymTensor2& operator-=(const SymTensor2& o) {
    a11 -= o.a11; a22 -= o.a22; a33 -= o.a33;
    a12 -= o.a12; a13 -= o.a13; a23 -= o.a23;
    return *this;
  }

  KOKKOS_INLINE_FUNCTION Real trace() const { return a11 + a22 + a33; }
  KOKKOS_INLINE_FUNCTION Real invariant_I1() const { return trace(); }
  KOKKOS_INLINE_FUNCTION Real invariant_I2() const {
    return a11 * a22 + a22 * a33 + a33 * a11 - a12 * a12 - a13 * a13 - a23 * a23;
  }
  KOKKOS_INLINE_FUNCTION Real det() const {
    return a11 * (a22 * a33 - a23 * a23) - a12 * (a12 * a33 - a23 * a13) +
           a13 * (a12 * a23 - a22 * a13);
  }
  KOKKOS_INLINE_FUNCTION Real invariant_I3() const { return det(); }

  KOKKOS_INLINE_FUNCTION Real double_dot(const SymTensor2& b) const {
    return a11 * b.a11 + a22 * b.a22 + a33 * b.a33 +
           2.0 * (a12 * b.a12 + a13 * b.a13 + a23 * b.a23);
  }

  KOKKOS_INLINE_FUNCTION Real frobenius_norm() const {
    return Kokkos::sqrt(double_dot(*this));
  }

  KOKKOS_INLINE_FUNCTION SymTensor2 square() const {
    return SymTensor2{
        a11 * a11 + a12 * a12 + a13 * a13,
        a12 * a12 + a22 * a22 + a23 * a23,
        a13 * a13 + a23 * a23 + a33 * a33,
        a11 * a12 + a12 * a22 + a13 * a23,
        a11 * a13 + a12 * a23 + a13 * a33,
        a12 * a13 + a22 * a23 + a23 * a33,
    };
  }

  // Exact cyclic Jacobi eigendecomposition (machine-precision even for degenerate spectra).
  EigenSystem3 eigendecompose() const;

  // Exact Euclidean (Frobenius-norm) projection onto the unit-trace PSD spectrahedron:
  // lambda_k >= 0 and sum_k lambda_k == 1.
  SymTensor2 project_realizable() const;

  // Returns true if |trace - 1| <= tol and min_eigenvalue >= -tol.
  bool is_realizable(Real tol = 1e-10) const;
};

KOKKOS_INLINE_FUNCTION SymTensor2 operator*(Real s, const SymTensor2& a) { return a * s; }

/**
 * Skew-symmetric 2nd-order 3D tensor (vorticity W = 0.5 * (L - L^T)).
 * Stores upper-triangular entries (w12, w13, w23); W(j, i) = -W(i, j).
 */
struct SkewTensor2 {
  Real w12{0.0};
  Real w13{0.0};
  Real w23{0.0};

  KOKKOS_INLINE_FUNCTION Real operator()(int i, int j) const {
    if (i == j) return 0.0;
    if (i == 0 && j == 1) return w12;
    if (i == 1 && j == 0) return -w12;
    if (i == 0 && j == 2) return w13;
    if (i == 2 && j == 0) return -w13;
    if (i == 1 && j == 2) return w23;
    return -w23;
  }
};

/**
 * General 3x3 velocity gradient tensor L_{ij} = du_i / dx_j.
 */
struct Mat3 {
  Real m[3][3]{};

  KOKKOS_INLINE_FUNCTION Real& operator()(int i, int j) { return m[i][j]; }
  KOKKOS_INLINE_FUNCTION Real operator()(int i, int j) const { return m[i][j]; }

  KOKKOS_INLINE_FUNCTION SymTensor2 rate_of_deformation() const {
    return SymTensor2{
        m[0][0],
        m[1][1],
        m[2][2],
        0.5 * (m[0][1] + m[1][0]),
        0.5 * (m[0][2] + m[2][0]),
        0.5 * (m[1][2] + m[2][1]),
    };
  }

  KOKKOS_INLINE_FUNCTION SkewTensor2 vorticity() const {
    return SkewTensor2{
        0.5 * (m[0][1] - m[1][0]),
        0.5 * (m[0][2] - m[2][0]),
        0.5 * (m[1][2] - m[2][1]),
    };
  }

  KOKKOS_INLINE_FUNCTION Real shear_rate() const {
    const SymTensor2 D = rate_of_deformation();
    const Real val = 2.0 * D.double_dot(D);
    return (val > 0.0) ? Kokkos::sqrt(val) : 0.0;
  }
};

/**
 * 4th-order orientation tensor A4 with minor and major symmetries
 * (A_{ijkl} = A_{jikl} = A_{ijlk} = A_{klij}), stored in standard Voigt index order
 * (0:11, 1:22, 2:33, 3:23, 4:13, 5:12) as raw tensor values A_{(ij)(kl)} (no factors of 2).
 */
struct SymTensor4 {
  Real c[6][6]{};

  Real operator()(int i, int j, int k, int l) const;

  // Double contraction (A4 : D)_{ij} = sum_{k,l} A_{ijkl} D_{kl}
  SymTensor2 contract(const SymTensor2& D) const;

  // Normalization contraction B_{ij} = sum_k A_{ijkk} (must equal A_{ij})
  SymTensor2 trace_contract() const;

  // Minimum eigenvalue of the 6x6 symmetric Kelvin-Mandel matrix (PSD iff >= 0)
  Real min_mandel_eigenvalue() const;

  // Maximum violation of total symmetry A_{ijkl} == A_{ikjl}
  Real max_total_symmetry_error() const;
};

enum class ClosureModel : uint8_t {
  Linear = 0,
  Quadratic = 1,
  Hybrid = 2,
  IBOF = 3,
};

enum class OrientationModel : uint8_t {
  Jeffery = 0,
  FolgarTucker = 1,
  RSC = 2,
  ARD_RSC = 3,
};

/**
 * Phelps-Tucker (2009) Anisotropic Rotary Diffusion (ARD) dimensionless parameters:
 *   D_r = b1 * I + b2 * A + b3 * A^2 + (b4 / gdot) * D + (b5 / gdot^2) * D^2
 * Reduces identically to Folgar-Tucker / RSC when b1 = C_I and b2 = b3 = b4 = b5 = 0.
 */
struct ARDParams {
  Real b1{0.01};
  Real b2{0.0};
  Real b3{0.0};
  Real b4{0.0};
  Real b5{0.0};
};

/**
 * Phelps-Tucker (2013) hydrodynamic buckling fiber length attrition model parameters.
 */
struct FiberLengthParams {
  Real initial_length{1.0e-3};   // Initial fiber length L0 [m]
  Real fiber_diameter{1.3e-5};   // Fiber diameter d_f [m]
  Real fiber_modulus{7.2e10};    // Fiber axial Young's modulus E_f [Pa]
  Real drag_coeff{1.0};          // Hydrodynamic drag coefficient zeta [-]
  Real breakage_coeff{0.01};     // Dimensionless breakage rate parameter C_B [-]
  Real min_length{1.3e-5};       // Physical floor (1 diameter) [m]

  // Unbreakable equilibrium length L_eq = d_f * (pi^3 * E_f / (4 * zeta * eta * gdot))^(1/4)
  Real unbreakable_length(Real viscosity, Real shear_rate) const;

  // Breakage probability rate P(L) [1/s]
  Real breakage_rate(Real length, Real viscosity, Real shear_rate) const;
};

struct OrientationParams {
  OrientationModel model{OrientationModel::RSC};
  ClosureModel closure{ClosureModel::IBOF};
  Real aspect_ratio{25.0};  // Fiber aspect ratio a_r = L / D
  Real ci{0.01};            // Folgar-Tucker interaction coefficient C_I
  Real kappa{0.1};          // RSC strain-reduction factor kappa in (0, 1]
  ARDParams ard{};          // Phelps-Tucker ARD parameters (used by ARD_RSC)
  bool enable_length_attrition{false};
  FiberLengthParams length_params{};

  KOKKOS_INLINE_FUNCTION Real shape_factor() const {
    const Real ar2 = aspect_ratio * aspect_ratio;
    return (ar2 - 1.0) / (ar2 + 1.0);
  }
};

// --- 4th-order closure approximations ---
SymTensor4 closure_linear(const SymTensor2& A);
SymTensor4 closure_quadratic(const SymTensor2& A);
SymTensor4 closure_hybrid(const SymTensor2& A);
SymTensor4 closure_ibof(const SymTensor2& A);
SymTensor4 compute_closure(const SymTensor2& A, ClosureModel model);
SymTensor2 contract_closure(const SymTensor2& A, const SymTensor2& D, ClosureModel model);

// --- Pointwise continuum evolution ODEs ---
SymTensor2 orientation_rhs(
    const SymTensor2& A,
    const SymTensor2& D,
    const SkewTensor2& W,
    const OrientationParams& params);

SymTensor2 orientation_rhs(
    const SymTensor2& A, const Mat3& grad_u, const OrientationParams& params);

/**
 * Integrates dA/dt = orientation_rhs(A, grad_u, params) over dt using adaptive sub-stepped
 * RK4 (with realizability projection) for arbitrary shear rates.
 */
SymTensor2 evolve_orientation_ode(
    const SymTensor2& A0,
    const Mat3& grad_u,
    Real dt,
    const OrientationParams& params,
    int min_substeps = 1);

/**
 * Integrates the Phelps-Tucker fiber mean-length attrition ODE over dt:
 *   dL/dt = -P(L) * (L - L_eq)  for L > L_eq, else 0.
 */
Real evolve_length_ode(
    Real L0,
    Real viscosity,
    Real shear_rate,
    Real dt,
    const FiberLengthParams& params,
    int min_substeps = 1);

/**
 * Discrete Phelps-Tucker Fiber Length Distribution (FLD) population balance model.
 * Conserves total fiber length sum_i N_i * L_i identically during hydrodynamic buckling breakage.
 */
struct FiberLengthDistribution {
  std::vector<Real> lengths;  // Bin fiber lengths L_i [m] (strictly increasing)
  std::vector<Real> counts;   // Number density N_i per bin (>= 0)

  Real number_average() const;
  Real weight_average() const;
  Real total_fiber_length() const;
};

void evolve_length_distribution(
    FiberLengthDistribution& fld,
    Real viscosity,
    Real shear_rate,
    Real dt,
    const FiberLengthParams& params,
    int substeps = 20);

// --- 3D FVM Advection-Evolution Solver on HybridMesh ---

enum class FiberPatchBCType : uint8_t {
  Wall = 0,      // No-slip wall for velocity gradient, zero advective flux
  Inlet = 1,     // Prescribed inlet orientation tensor & fiber length
  Outlet = 2,    // Zero-gradient outflow
  Symmetry = 3,  // Slip / zero-normal-flux symmetry plane
};

struct FiberPatchBC {
  FiberPatchBCType type{FiberPatchBCType::Wall};
  Vec3 velocity{0.0, 0.0, 0.0};
  bool fixed_velocity{false};
  SymTensor2 inlet_A{SymTensor2::isotropic()};
  Real inlet_length{1.0e-3};
};

/**
 * Cell-centered Kokkos Device SoA state for 3D FVM fiber orientation and length transport.
 */
struct FiberFieldState {
  Index num_cells{0};

  View1D<Real> a11;
  View1D<Real> a22;
  View1D<Real> a33;
  View1D<Real> a12;
  View1D<Real> a13;
  View1D<Real> a23;
  View1D<Real> fiber_length;
  View1D<Real> gamma_dot;

  FiberFieldState() = default;
  explicit FiberFieldState(const mesh::HybridMesh& mesh) { allocate(mesh.num_cells()); }

  void allocate(Index n_cells);
  void initialize(const SymTensor2& A0, Real L0 = 1.0e-3);

  std::vector<Real> host_a11() const;
  std::vector<Real> host_a22() const;
  std::vector<Real> host_a33() const;
  std::vector<Real> host_a12() const;
  std::vector<Real> host_a13() const;
  std::vector<Real> host_a23() const;
  std::vector<Real> host_fiber_length() const;
  std::vector<Real> host_gamma_dot() const;
  std::vector<SymTensor2> host_all_tensors() const;
};

/**
 * 3D Cell-Centered FVM Advection-Evolution Solver for Fiber Orientation & Length Attrition
 * on arbitrary OpenMold HybridMesh (Prism, Hex, Tet, Pyramid).
 *
 * - Reconstructs cell-centered velocity gradient L = grad(u) via Weighted Least-Squares (WLSQ)
 *   with boundary-condition awareness (capturing exact wall shear rates on thin-wall BLM prisms).
 * - Computes vorticity W, rate-of-deformation D, and generalized shear rate gdot = sqrt(2 D:D).
 * - Advances A via realizability-preserving upwind FVM + SSP-RK2 advection and locally sub-stepped
 *   semi-implicit source integration with exact Frobenius realizability projection.
 */
class FiberOrientationSolver {
 public:
  FiberOrientationSolver(const mesh::HybridMesh& mesh, const OrientationParams& params);

  void set_patch_bc(const std::string& patch_name, const FiberPatchBC& bc);
  void set_patch_bc(int32_t patch_id, const FiberPatchBC& bc);
  const FiberPatchBC& patch_bc(int32_t patch_id) const;

  void initialize(const SymTensor2& A0 = SymTensor2::isotropic(), Real L0 = -1.0);

  // Computes WLSQ velocity gradient L_{ij} = du_i/dx_j in every cell.
  void compute_velocity_gradients(
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      std::vector<Mat3>& grad_u) const;

  // Computes stable advective CFL timestep dt = cfl * min_c (V_c / sum_{inflow} |F_f|).
  Real compute_cfl_dt(
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      Real cfl = 0.5) const;

  // Advances fiber orientation tensor (and optional fiber length) by dt using host velocity fields.
  void step(
      Real dt,
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      const std::vector<Real>& viscosity = {},
      const std::vector<uint8_t>& frozen = {});

  // Advances fiber orientation tensor using Kokkos Device Views (e.g., directly from FVMState).
  void step(
      Real dt,
      const View1D<Real>& ux,
      const View1D<Real>& uy,
      const View1D<Real>& uz,
      const View1D<Real>& viscosity = {},
      const View1D<uint8_t>& frozen = {});

  FiberFieldState& state() { return state_; }
  const FiberFieldState& state() const { return state_; }
  const OrientationParams& params() const { return params_; }
  void set_params(const OrientationParams& p) { params_ = p; }

 private:
  struct MeshCache {
    Index n_cells{0};
    Index n_faces{0};
    Index n_int_faces{0};
    std::vector<Real> cell_vol, cell_cx, cell_cy, cell_cz;
    std::vector<Index> f_own, f_nei;
    std::vector<int32_t> f_pat;
    std::vector<Offset> cf_off;
    std::vector<Index> cf_ids;
    std::vector<int8_t> cf_sgn;
    std::vector<Real> f_cx, f_cy, f_cz;
    std::vector<Real> f_sx, f_sy, f_sz;
    std::vector<Real> f_w;
  };

  const mesh::HybridMesh& mesh_;
  OrientationParams params_;
  FiberFieldState state_;
  std::vector<FiberPatchBC> patch_bcs_;
  MeshCache m_;

  // Host-side working state synced with Kokkos views
  std::vector<SymTensor2> h_A_;
  std::vector<Real> h_L_;
  std::vector<Real> h_gdot_;

  void build_mesh_cache();
  void sync_host_to_device();
  void compute_face_fluxes(
      const std::vector<Real>& ux,
      const std::vector<Real>& uy,
      const std::vector<Real>& uz,
      std::vector<Real>& flux_f) const;
};

}  // namespace openmold::fibers
