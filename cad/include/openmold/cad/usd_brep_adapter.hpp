#pragma once

#include <openmold/cad/brep_kernel.hpp>

#include <memory>
#include <string>

namespace openmold::cad {

/**
 * Pure Apache-2.0 parametric & exact-rectilinear-CSG B-Rep fallback kernel.
 * Supports box, plate, ribbed plate, L-bracket (plain and ribbed), cylinder,
 * arbitrary rectilinear solid Booleans, mold-cavity subtraction, face-tag rules,
 * and watertight manifold tessellation without heavy USD/SMLib dependencies.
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
};

/**
 * NVIDIA-Omniverse USD BRep (SMLib, Apache-2.0) adapter.
 * When compiled with -DOPENMOLD_HAS_USD_BREP=1, dispatches NURBS B-rep loading,
 * exact solid Booleans, and curvature-adaptive tessellation to NVIDIA usd-brep (SMLib).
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

 private:
  NativeBRepKernel fallback_;
};

std::unique_ptr<IBRepKernel> create_default_brep_kernel();

}  // namespace openmold::cad
