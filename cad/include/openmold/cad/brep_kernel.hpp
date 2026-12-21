#pragma once

#include <openmold/cad/surface_mesh.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace openmold::cad {

enum class BooleanOp : uint8_t {
  Union = 0,
  Subtract = 1,
  Intersect = 2,
};

struct TessellationParams {
  Real max_edge_length{0.005};
  Real min_edge_length{1e-4};
  Real chord_tolerance{1e-4};
  Index cylinder_segments{32};
  bool heal_surface{true};
};

// Opaque handle carrying either a native analytic/CSG representation or an NVIDIA usd-brep SMLib solid.
struct BRepBodyData;

struct BRepBody {
  std::string name;
  std::string source_format{"native_brep"};
  bool is_exact_nurbs{false};
  BoundingBox bbox{};
  std::shared_ptr<BRepBodyData> impl;

  bool valid() const noexcept { return impl != nullptr; }
};

/**
 * Abstract B-Rep CAD kernel interface for OpenMold (100% Apache-2.0).
 * Implementations wrap either NVIDIA-Omniverse usd-brep (SMLib) when OPENMOLD_HAS_USD_BREP
 * is enabled, or the built-in parametric/CSG NativeBRepKernel fallback for lightweight CI builds.
 */
class IBRepKernel {
 public:
  virtual ~IBRepKernel() = default;

  virtual std::string kernel_name() const = 0;
  virtual bool has_exact_nurbs() const = 0;

  // --- OpenUSD (.usda/.usd) B-Rep I/O ---
  virtual BRepBody load_usd(const std::string& filepath) = 0;
  virtual void save_usd(
      const BRepBody& body,
      const std::string& filepath,
      const TessellationParams& params = {}) const = 0;

  // --- Parametric Solid Primitives & Thin-Wall Part Builders ---
  virtual BRepBody make_box(
      Real lx,
      Real ly,
      Real lz,
      Vec3 origin = {0.0, 0.0, 0.0},
      const std::string& name = "box") = 0;

  virtual BRepBody make_plate(
      Real lx,
      Real ly,
      Real thickness,
      const std::string& name = "plate") = 0;

  virtual BRepBody make_ribbed_plate(
      Real lx,
      Real ly,
      Real base_thickness,
      Real rib_thickness,
      Real rib_height,
      Index num_ribs = 1,
      const std::string& name = "ribbed_plate") = 0;

  virtual BRepBody make_l_bracket(
      Real leg1_length,
      Real leg2_length,
      Real width,
      Real thickness,
      Real rib_thickness = 0.0,
      Real rib_height = 0.0,
      const std::string& name = "l_bracket") = 0;

  virtual BRepBody make_cylinder(
      Real radius,
      Real height,
      Vec3 base_center = {0.0, 0.0, 0.0},
      Vec3 axis = {0.0, 0.0, 1.0},
      const std::string& name = "cylinder") = 0;

  // --- Solid Booleans & Mold Tooling Operations ---
  virtual BRepBody boolean_op(
      const BRepBody& a,
      const BRepBody& b,
      BooleanOp op,
      const std::string& name = "") = 0;

  // Mold-block cavity subtraction: Omega_mold = Omega_block \ Omega_cavity
  virtual BRepBody subtract_mold_cavity(
      const BRepBody& mold_block,
      const BRepBody& part_cavity,
      const std::string& name = "mold_with_cavity") = 0;

  // --- Exact Face Tagging (gates, parting surfaces, cooling walls, inserts) ---
  virtual void tag_faces_by_box(
      BRepBody& body,
      const BoundingBox& region,
      const std::string& tag_name) = 0;

  virtual void tag_faces_by_normal(
      BRepBody& body,
      const Vec3& normal_dir,
      Real min_dot,
      const std::string& tag_name) = 0;

  // --- Curvature-Adaptive Watertight Surface Tessellation ---
  virtual SurfaceMesh tessellate(
      const BRepBody& body,
      const TessellationParams& params = {}) const = 0;
};

}  // namespace openmold::cad
