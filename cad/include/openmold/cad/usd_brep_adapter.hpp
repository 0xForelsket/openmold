#pragma once

#include <openmold/cad/brep_kernel.hpp>

#include <memory>
#include <string>

namespace openmold::cad {

struct WarpageMorphOptions {
  // Compensation scale factor alpha in x_comp = x - alpha * u_warp(x).
  Real compensation_factor{1.0};
  // Smooth RBF shape / support radius (<= 0 auto-computed from point cloud spacing & bbox).
  Real rbf_support_radius{0.0};
  // Tikhonov ridge regularization for RBF collocation matrix conditioning.
  Real rbf_regularization{1e-10};
  // Maximum sample points for direct dense RBF solve; larger clouds use local smooth Wendland/IDW.
  Index max_control_samples{512};
  // Dihedral-angle threshold (degrees) identifying smooth edges for G1 continuity diagnostics.
  Real g1_feature_angle_deg{35.0};
  // Maximum acceptable G1 normal deviation (degrees) across smooth edges.
  Real max_g1_deviation_tol_deg{5.0};
  // When compiled with OPENMOLD_HAS_USD_BREP, convert analytic faces to NURBS and morph control nets directly.
  bool preserve_exact_nurbs{true};
};

struct WarpageMorphReport {
  bool used_exact_nurbs_control_points{false};
  Index num_morphed_points{0};
  Index num_morphed_nurbs_surfaces{0};
  Index num_morphed_nurbs_curves{0};
  Real max_applied_displacement{0.0};
  Real rms_sample_fit_error{0.0};
  Real max_g1_normal_deviation_deg{0.0};
  Real mean_g1_normal_deviation_deg{0.0};
  Real pre_morph_volume{0.0};
  Real post_morph_volume{0.0};
  bool g1_continuous{true};
};

/**
 * Pure Apache-2.0 parametric & exact-rectilinear-CSG B-Rep fallback kernel.
 * Supports box, plate, ribbed plate, L-bracket (plain and ribbed), cylinder,
 * arbitrary rectilinear solid Booleans, mold-cavity subtraction, face-tag rules,
 * CAD-level reverse-warpage morphing, and watertight manifold tessellation without
 * heavy USD/SMLib dependencies.
 */
class NativeBRepKernel : public IBRepKernel {
 public:
  NativeBRepKernel() = default;
  ~NativeBRepKernel() override = default;

  std::string kernel_name() const override { return "NativeBRepKernel"; }
  bool has_exact_nurbs() const override { return false; }

  BRepBody load_usd(const std::string& filepath) override;
  void save_usd(
      const BRepBody& body,
      const std::string& filepath,
      const TessellationParams& params = {}) const override;

  BRepBody make_box(
      Real lx,
      Real ly,
      Real lz,
      Vec3 origin = {0.0, 0.0, 0.0},
      const std::string& name = "box") override;

  BRepBody make_plate(
      Real lx,
      Real ly,
      Real thickness,
      const std::string& name = "plate") override;

  BRepBody make_ribbed_plate(
      Real lx,
      Real ly,
      Real base_thickness,
      Real rib_thickness,
      Real rib_height,
      Index num_ribs = 1,
      const std::string& name = "ribbed_plate") override;

  BRepBody make_l_bracket(
      Real leg1_length,
      Real leg2_length,
      Real width,
      Real thickness,
      Real rib_thickness = 0.0,
      Real rib_height = 0.0,
      const std::string& name = "l_bracket") override;

  BRepBody make_cylinder(
      Real radius,
      Real height,
      Vec3 base_center = {0.0, 0.0, 0.0},
      Vec3 axis = {0.0, 0.0, 1.0},
      const std::string& name = "cylinder") override;

  BRepBody boolean_op(
      const BRepBody& a,
      const BRepBody& b,
      BooleanOp op,
      const std::string& name = "") override;

  BRepBody subtract_mold_cavity(
      const BRepBody& mold_block,
      const BRepBody& part_cavity,
      const std::string& name = "mold_with_cavity") override;

  void tag_faces_by_box(
      BRepBody& body,
      const BoundingBox& region,
      const std::string& tag_name) override;

  void tag_faces_by_normal(
      BRepBody& body,
      const Vec3& normal_dir,
      Real min_dot,
      const std::string& tag_name) override;

  SurfaceMesh tessellate(
      const BRepBody& body,
      const TessellationParams& params = {}) const override;

  // CAD-level reverse-warpage surface morphing (smooth C^2 RBF / IDW displacement field
  // with exact linear reproduction and G1 tangent continuity diagnostics).
  BRepBody morph_brep_for_warpage_compensation(
      const BRepBody& body,
      const std::vector<Vec3>& sample_points,
      const std::vector<Vec3>& warpage_displacements,
      const WarpageMorphOptions& options = {},
      WarpageMorphReport* report = nullptr,
      const TessellationParams& tess_params = {}) const;
};

/**
 * NVIDIA-Omniverse USD BRep (SMLib / SM_API / SM_API_USD, Apache-2.0) adapter.
 * When compiled with -DOPENMOLD_HAS_USD_BREP=1, dispatches exact NURBS B-Rep
 * modeling, Booleans, curvature-adaptive tessellation, NURBS control-point
 * reverse-warpage morphing, and (with OPENMOLD_HAS_USD_BREP_USD_IO=1) USD
 * PrelimBrep stage I/O directly to NVIDIA-Omniverse/usd-brep.
 * Otherwise seamlessly delegates to NativeBRepKernel for zero-dependency CI builds.
 */
class UsdBRepAdapter final : public IBRepKernel {
 public:
  UsdBRepAdapter();
  ~UsdBRepAdapter() override = default;

  std::string kernel_name() const override;
  bool has_exact_nurbs() const override;

  BRepBody load_usd(const std::string& filepath) override;
  void save_usd(
      const BRepBody& body,
      const std::string& filepath,
      const TessellationParams& params = {}) const override;

  BRepBody make_box(
      Real lx,
      Real ly,
      Real lz,
      Vec3 origin = {0.0, 0.0, 0.0},
      const std::string& name = "box") override;

  BRepBody make_plate(
      Real lx,
      Real ly,
      Real thickness,
      const std::string& name = "plate") override;

  BRepBody make_ribbed_plate(
      Real lx,
      Real ly,
      Real base_thickness,
      Real rib_thickness,
      Real rib_height,
      Index num_ribs = 1,
      const std::string& name = "ribbed_plate") override;

  BRepBody make_l_bracket(
      Real leg1_length,
      Real leg2_length,
      Real width,
      Real thickness,
      Real rib_thickness = 0.0,
      Real rib_height = 0.0,
      const std::string& name = "l_bracket") override;

  BRepBody make_cylinder(
      Real radius,
      Real height,
      Vec3 base_center = {0.0, 0.0, 0.0},
      Vec3 axis = {0.0, 0.0, 1.0},
      const std::string& name = "cylinder") override;

  BRepBody boolean_op(
      const BRepBody& a,
      const BRepBody& b,
      BooleanOp op,
      const std::string& name = "") override;

  BRepBody subtract_mold_cavity(
      const BRepBody& mold_block,
      const BRepBody& part_cavity,
      const std::string& name = "mold_with_cavity") override;

  void tag_faces_by_box(
      BRepBody& body,
      const BoundingBox& region,
      const std::string& tag_name) override;

  void tag_faces_by_normal(
      BRepBody& body,
      const Vec3& normal_dir,
      Real min_dot,
      const std::string& tag_name) override;

  SurfaceMesh tessellate(
      const BRepBody& body,
      const TessellationParams& params = {}) const override;

  // CAD-level reverse-warpage compensation morphing:
  // - Under OPENMOLD_HAS_USD_BREP on an SMLib B-Rep: converts to exact NURBS via
  //   SmApiTurnToNurbs and morphs SmBSplineSurface / SmBSplineCurve control nets &
  //   SmVertex positions directly, then heals via SmApiHealBrep.
  // - On NativeBRepKernel bodies: applies smooth C^2 RBF / IDW morphing with G1 diagnostics.
  BRepBody morph_brep_for_warpage_compensation(
      const BRepBody& body,
      const std::vector<Vec3>& sample_points,
      const std::vector<Vec3>& warpage_displacements,
      const WarpageMorphOptions& options = {},
      WarpageMorphReport* report = nullptr,
      const TessellationParams& tess_params = {}) const;

 private:
  NativeBRepKernel fallback_;
};

// Convenience free-function entry point dispatching through UsdBRepAdapter.
BRepBody morph_brep_for_warpage_compensation(
    const BRepBody& body,
    const std::vector<Vec3>& sample_points,
    const std::vector<Vec3>& warpage_displacements,
    const WarpageMorphOptions& options = {},
    WarpageMorphReport* report = nullptr,
    const TessellationParams& tess_params = {});

std::unique_ptr<IBRepKernel> create_default_brep_kernel();

}  // namespace openmold::cad
