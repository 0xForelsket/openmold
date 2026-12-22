#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/cad/brep_kernel.hpp>
#include <openmold/cad/surface_mesh.hpp>
#include <openmold/cad/usd_brep_adapter.hpp>
#include <openmold/mesher/blm_mesher.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using namespace openmold;
using namespace openmold::cad;
using namespace openmold::mesher;

namespace {

constexpr Real kPi = 3.14159265358979323846;

// Geometry 1: Watertight drafted hollow cylindrical boss protruding from a thin plate
// (curved drafted outer/inner walls + circular T-junction root + blind bore + named patches).
SurfaceMesh make_drafted_hollow_boss_on_plate(Real& analytic_approx_vol) {
  const Real half_w = 0.020;       // 40mm x 40mm square plate
  const Real h_plate = 0.0025;     // 2.5mm base plate thickness
  const Real h_boss = 0.0120;      // 12.0mm protruding boss height
  const Real r_out_base = 0.0060;  // 6.0mm outer radius at root
  const Real r_out_top = 0.0053;   // 5.3mm outer radius at top (~3.3 deg exterior draft)
  const Real r_in_base = 0.0032;   // 3.2mm inner bore radius at floor
  const Real r_in_top = 0.0036;    // 3.6mm inner bore radius at top (~1.9 deg interior draft)
  const int n_seg = 16;            // multiple of 4 => exact square-to-circle apron topology
  const int n_axial = 3;

  const Real v_plate = (2.0 * half_w) * (2.0 * half_w) * h_plate;
  const Real v_outer_frust =
      (kPi * h_boss / 3.0) * (r_out_base * r_out_base + r_out_base * r_out_top + r_out_top * r_out_top);
  const Real v_inner_frust =
      (kPi * h_boss / 3.0) * (r_in_base * r_in_base + r_in_base * r_in_top + r_in_top * r_in_top);
  analytic_approx_vol = v_plate + v_outer_frust - v_inner_frust;

  SurfaceMesh mesh;
  const int32_t tag_bot = mesh.register_tag("plate_bottom");
  const int32_t tag_top = mesh.register_tag("plate_top");
  const int32_t tag_side = mesh.register_tag("plate_side");
  const int32_t tag_gate = mesh.register_tag("gate");
  const int32_t tag_boss_out = mesh.register_tag("boss_outer");
  const int32_t tag_boss_top = mesh.register_tag("boss_top");
  const int32_t tag_boss_bore = mesh.register_tag("boss_bore");

  // Map index s in [0, n_seg) onto square perimeter [-half_w, half_w]^2 CCW starting at (+half_w, -half_w).
  const int per_side = n_seg / 4;
  auto square_xy = [&](int s) -> std::pair<Real, Real> {
    const int side = (s / per_side) % 4;
    const Real frac = static_cast<Real>(s % per_side) / static_cast<Real>(per_side);
    const Real u = -half_w + 2.0 * half_w * frac;
    switch (side) {
      case 0: return {half_w, u};    // +X edge going +Y
      case 1: return {-u, half_w};   // +Y edge going -X
      case 2: return {-half_w, -u};  // -X edge going -Y
      default: return {u, -half_w};  // -Y edge going +X
    }
  };
  // Align circle angles with the square perimeter starting at -pi/4 (+half_w, -half_w).
  auto circle_xy = [&](int s, Real r) -> std::pair<Real, Real> {
    const Real ang = -0.25 * kPi + (2.0 * kPi * static_cast<Real>(s)) / static_cast<Real>(n_seg);
    return {r * std::cos(ang), r * std::sin(ang)};
  };

  // Bottom and top outer square perimeter rings.
  std::vector<Index> sq_bot(n_seg), sq_top(n_seg);
  for (int s = 0; s < n_seg; ++s) {
    const auto [x, y] = square_xy(s);
    sq_bot[s] = mesh.add_vertex(Vec3{x, y, 0.0});
    sq_top[s] = mesh.add_vertex(Vec3{x, y, h_plate});
  }
  const Index bot_center = mesh.add_vertex(Vec3{0.0, 0.0, 0.0});

  // Boss outer drafted rings (k = 0..n_axial) and inner bore drafted rings (k = 0..n_axial).
  std::vector<std::vector<Index>> boss_out(n_axial + 1, std::vector<Index>(n_seg));
  std::vector<std::vector<Index>> boss_in(n_axial + 1, std::vector<Index>(n_seg));
  for (int k = 0; k <= n_axial; ++k) {
    const Real t = static_cast<Real>(k) / static_cast<Real>(n_axial);
    const Real z = h_plate + t * h_boss;
    const Real ro = r_out_base + t * (r_out_top - r_out_base);
    const Real ri = r_in_base + t * (r_in_top - r_in_base);
    for (int s = 0; s < n_seg; ++s) {
      const auto [xo, yo] = circle_xy(s, ro);
      const auto [xi, yi] = circle_xy(s, ri);
      boss_out[k][s] = mesh.add_vertex(Vec3{xo, yo, z});
      boss_in[k][s] = mesh.add_vertex(Vec3{xi, yi, z});
    }
  }
  const Index bore_floor_center = mesh.add_vertex(Vec3{0.0, 0.0, h_plate});

  auto add_quad = [&](Index a, Index b, Index c, Index d, int32_t tag) {
    mesh.add_triangle(a, b, c, tag);
    mesh.add_triangle(a, c, d, tag);
  };

  for (int s = 0; s < n_seg; ++s) {
    const int sn = (s + 1) % n_seg;
    // 1. Plate bottom (outward normal -Z).
    mesh.add_triangle(bot_center, sq_bot[sn], sq_bot[s], tag_bot);

    // 2. Plate outer perimeter side walls (tag -X side as "gate").
    const int side = (s / per_side) % 4;
    const int32_t wall_tag = (side == 2) ? tag_gate : tag_side;
    add_quad(sq_bot[s], sq_bot[sn], sq_top[sn], sq_top[s], wall_tag);

    // 3. Plate top apron connecting outer square to boss outer root (outward normal +Z).
    add_quad(boss_out[0][s], sq_top[s], sq_top[sn], boss_out[0][sn], tag_top);

    // 4. Boss outer drafted frustum wall (outward normal radially outward).
    for (int k = 0; k < n_axial; ++k) {
      add_quad(boss_out[k][s], boss_out[k][sn], boss_out[k + 1][sn], boss_out[k + 1][s], tag_boss_out);
    }

    // 5. Boss top annular rim (outward normal +Z).
    add_quad(boss_in[n_axial][s], boss_out[n_axial][s], boss_out[n_axial][sn], boss_in[n_axial][sn],
             tag_boss_top);

    // 6. Boss inner drafted bore wall (outward normal radially INWARD toward bore axis).
    for (int k = 0; k < n_axial; ++k) {
      add_quad(boss_in[k][sn], boss_in[k][s], boss_in[k + 1][s], boss_in[k + 1][sn], tag_boss_bore);
    }

    // 7. Boss inner bore floor at z = h_plate (outward normal +Z into bore void).
    mesh.add_triangle(bore_floor_center, boss_in[0][s], boss_in[0][sn], tag_boss_bore);
  }

  return mesh;
}

// Geometry 3: Thin snap-fit cantilever hook with an exact 30-degree acute undercut lip.
// Profile in XZ extruded along Y in [0, width]:
//   - Base anchor: [0, 4mm] x [0, 5.5mm]
//   - Cantilever beam: [4mm, 18mm] x [0, 2.0mm]
//   - Snap-fit barb: vertical undercut face at x = 18mm rising to z = 3.4641mm, then
//     30-degree ramp descending linearly to exact 30.0 deg wedge tip at (x = 24mm, z = 0).
SurfaceMesh make_snap_fit_cantilever_hook(Real& exact_volume) {
  const Real width = 0.010;  // 10mm width in Y
  const int ny = 2;          // 2 slices along Y

  // 2D CCW polygon in XZ plane (with intermediate nodes along long edges for good aspect ratios):
  const Real z_peak = 0.006 * std::tan(30.0 * kPi / 180.0);  // 3.4641016 mm => EXACT 30 deg tip!
  const std::vector<std::pair<Real, Real>> poly = {
      {0.000, 0.000},
      {0.004, 0.000},
      {0.011, 0.000},
      {0.018, 0.000},
      {0.024, 0.000},   // 30.0-degree acute razor tip!
      {0.021, 0.5 * z_peak},
      {0.018, z_peak},  // 60.0-degree barb crest
      {0.018, 0.0020},  // 270-degree concave undercut root
      {0.011, 0.0020},
      {0.004, 0.0020},  // concave anchor root
      {0.004, 0.0055},
      {0.000, 0.0055},
  };

  // Exact polygon area via shoelace formula.
  Real area2 = 0.0;
  for (size_t i = 0; i < poly.size(); ++i) {
    const auto& a = poly[i];
    const auto& b = poly[(i + 1) % poly.size()];
    area2 += a.first * b.second - b.first * a.second;
  }
  exact_volume = 0.5 * std::abs(area2) * width;

  // Explicit exact ear triangulation of the 12-vertex non-convex XZ polygon (CCW in XZ):
  // Indices:
  //   0:(0,0), 1:(4,0), 2:(11,0), 3:(18,0), 4:(24,0), 5:(21,z_peak/2),
  //   6:(18,z_peak), 7:(18,2), 8:(11,2), 9:(4,2), 10:(4,5.5), 11:(0,5.5)
  const std::vector<std::array<int, 3>> cap_tris = {
      // Base anchor block [0,4]x[0,5.5]
      {0, 1, 9}, {0, 9, 11}, {9, 10, 11},
      // Cantilever arm [4,18]x[0,2]
      {1, 2, 8}, {1, 8, 9},
      {2, 3, 7}, {2, 7, 8},
      // Acute 30-deg barb triangle (3, 4, 6) split cleanly at midpoint 5 and root 7:
      {3, 4, 5}, {3, 5, 7}, {7, 5, 6},
  };

  SurfaceMesh mesh;
  const int32_t tag_wall = mesh.register_tag("wall");
  const int32_t tag_gate = mesh.register_tag("gate");
  const int32_t tag_undercut = mesh.register_tag("undercut_lip");

  const size_t np = poly.size();
  std::vector<std::vector<Index>> ring(static_cast<size_t>(ny + 1), std::vector<Index>(np));
  for (int j = 0; j <= ny; ++j) {
    const Real y = (width * static_cast<Real>(j)) / static_cast<Real>(ny);
    for (size_t i = 0; i < np; ++i) {
      ring[j][i] = mesh.add_vertex(Vec3{poly[i].first, y, poly[i].second});
    }
  }

  // Side caps at y = 0 (outward normal -Y; in XZ CCW normal is +Y? Wait:
  // cross((dx,0,dz1), (dx2,0,dz2)) = (0, dz1*dx2 - dx1*dz2, 0) => for CCW in (x,z), normal is -Y!).
  for (const auto& ct : cap_tris) {
    // At y = 0, outward normal is -Y => keep (ct[0], ct[1], ct[2]).
    mesh.add_triangle(ring[0][ct[0]], ring[0][ct[1]], ring[0][ct[2]], tag_wall);
    // At y = width, outward normal is +Y => reverse (ct[0], ct[2], ct[1]).
    mesh.add_triangle(ring[ny][ct[0]], ring[ny][ct[2]], ring[ny][ct[1]], tag_wall);
  }

  // Perimeter extruded quads along Y.
  for (int j = 0; j < ny; ++j) {
    for (size_t i = 0; i < np; ++i) {
      const size_t in = (i + 1) % np;
      int32_t tag = tag_wall;
      if (i == 11) tag = tag_gate;             // x = 0 back wall
      else if (i == 4 || i == 5 || i == 6) tag = tag_undercut;  // 30-deg ramp + undercut face
      // Perimeter edge (i -> in) in CCW XZ polygon has outward normal = (edge x +Y).
      // Quad (ring[j][i], ring[j+1][i], ring[j+1][in], ring[j][in]) has normal:
      // (0, dy, 0) x (dx, 0, dz) = (dy*dz, 0, -dy*dx) = OUTWARD!
      mesh.add_triangle(ring[j][i], ring[j + 1][i], ring[j + 1][in], tag);
      mesh.add_triangle(ring[j][i], ring[j + 1][in], ring[j][in], tag);
    }
  }
  return mesh;
}

// Helper to verify every V&V invariant required across all 5 torture geometries.
void verify_blm_torture_invariants(
    const mesh::HybridMesh& vol,
    const BLMReport& rep,
    Real expected_volume,
    Real vol_rel_tol = 1e-7) {
  REQUIRE(rep.num_inverted_elements == 0);
  REQUIRE(vol.num_cells() > 0);
  REQUIRE(rep.num_prism_cells > 0);
  REQUIRE(rep.num_tet_cells > 0);
  REQUIRE(vol.min_cell_volume() > 0.0);
  REQUIRE(rep.min_cell_volume > 0.0);
  REQUIRE(vol.total_volume() == Catch::Approx(expected_volume).epsilon(vol_rel_tol));
  REQUIRE(vol.max_divergence_closure_error() < 1e-12);
  REQUIRE(rep.divergence_closure_error < 1e-12);
  REQUIRE(rep.max_blm_to_thickness_ratio <= 0.35 + 1e-9);
  REQUIRE(rep.min_scaled_jacobian > 0.0);
}

}  // namespace

TEST_CASE("Ugly-CAD Torture #1: Drafted hollow cylindrical boss on thin plate", "[parity][cad][blm][ugly]") {
  Real analytic_vol = 0.0;
  SurfaceMesh surf = make_drafted_hollow_boss_on_plate(analytic_vol);
  REQUIRE(surf.is_watertight());
  REQUIRE(surf.signed_volume() == Catch::Approx(analytic_vol).epsilon(0.02));

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.25;
  params.max_thickness_ratio = 0.35;
  params.seed_medial_core_points = true;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

  verify_blm_torture_invariants(vol, rep, surf.signed_volume(), 1e-7);

  // Verify all CAD face tags survived into HybridMesh boundary patches.
  for (const char* pname : {"plate_bottom", "plate_top", "boss_outer", "boss_bore", "gate"}) {
    const int32_t pid = vol.patch_id(pname);
    REQUIRE(pid >= 0);
    REQUIRE(!vol.patches()[pid].faces.empty());
  }
}

TEST_CASE("Ugly-CAD Torture #2: Intersecting cross-ribs (+ grid) with varying rib thickness", "[parity][cad][blm][ugly]") {
  auto kernel = create_default_brep_kernel();
  const Real lx = 0.048, ly = 0.048, H = 0.0025;
  const Real t_rx = 0.6 * H;    // 1.5 mm (t_r/H = 0.6)
  const Real t_ry = 0.48 * H;   // 1.2 mm (varying intersecting rib thickness)
  const Real h_rib = 0.0080;

  BRepBody plate = kernel->make_box(lx, ly, H, {0.0, 0.0, 0.0}, "base_plate");
  BRepBody rib_x = kernel->make_box(lx, t_rx, h_rib, {0.0, 0.5 * (ly - t_rx), H}, "rib_x");
  BRepBody rib_y = kernel->make_box(t_ry, ly, h_rib, {0.5 * (lx - t_ry), 0.0, H}, "rib_y");

  BRepBody cross_part = kernel->boolean_op(plate, rib_x, BooleanOp::Union, "plate_rx");
  cross_part = kernel->boolean_op(cross_part, rib_y, BooleanOp::Union, "cross_rib_housing");

  kernel->tag_faces_by_normal(cross_part, Vec3{0.0, 0.0, -1.0}, 0.99, "base_bottom");
  BoundingBox gate_box;
  gate_box.min_pt = Vec3{-1e-5, 0.014, -1e-5};
  gate_box.max_pt = Vec3{1e-5, 0.034, H + 1e-5};
  kernel->tag_faces_by_box(cross_part, gate_box, "gate");
  BoundingBox rib_zone;
  rib_zone.min_pt = Vec3{-1e-6, -1e-6, H + 1e-7};
  rib_zone.max_pt = Vec3{lx + 1e-6, ly + 1e-6, H + h_rib + 1e-6};
  kernel->tag_faces_by_box(cross_part, rib_zone, "rib_wall");

  TessellationParams tp;
  tp.max_edge_length = 0.012;
  SurfaceMesh surf = kernel->tessellate(cross_part, tp);
  REQUIRE(surf.is_watertight());

  const Real exact_vol = lx * ly * H + (lx * t_rx + ly * t_ry - t_rx * t_ry) * h_rib;
  REQUIRE(surf.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-9));

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.25;
  params.max_thickness_ratio = 0.35;
  params.target_total_height = 0.0008;  // exceeds 0.35 * 1.2mm = 0.42mm => must cap on thin rib!

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

  verify_blm_torture_invariants(vol, rep, exact_vol, 1e-7);
  REQUIRE(rep.num_capped_vertices > 0);
  REQUIRE(vol.patch_id("gate") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("gate")].faces.empty());
  REQUIRE(vol.patch_id("rib_wall") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("rib_wall")].faces.empty());
  REQUIRE(vol.patch_id("base_bottom") >= 0);
}

TEST_CASE("Ugly-CAD Torture #3: Thin snap-fit cantilever hook with acute 30-degree undercut lip", "[parity][cad][blm][ugly]") {
  Real exact_vol = 0.0;
  SurfaceMesh surf = make_snap_fit_cantilever_hook(exact_vol);
  REQUIRE(surf.is_watertight());
  REQUIRE(surf.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-9));

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.2;
  params.max_thickness_ratio = 0.35;
  params.enable_layer_pinch_off = true;
  params.pinch_off_angle_deg = 55.0;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

  verify_blm_torture_invariants(vol, rep, exact_vol, 1e-7);

  // Confirm adaptive local prism layer pinch-off genuinely activated at the 30-deg acute tip!
  REQUIRE(rep.num_pinched_vertices > 0);
  REQUIRE(rep.num_pyramid_cells > 0);
  REQUIRE(vol.patch_id("gate") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("gate")].faces.empty());
  REQUIRE(vol.patch_id("undercut_lip") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("undercut_lip")].faces.empty());
}

TEST_CASE("Ugly-CAD Torture #4: Stepped thick-to-thin electronic enclosure (4.0 mm -> 1.2 mm)", "[parity][cad][blm][ugly]") {
  auto kernel = create_default_brep_kernel();
  const Real ly = 0.032;
  const Real lx_thick = 0.022, h_thick = 0.0040;  // 4.0 mm thick section
  const Real lx_thin = 0.026, h_thin = 0.0012;    // 1.2 mm thin section (3.33x step!)
  const Real wall_t = 0.0018, wall_h = 0.0080;    // perimeter enclosure side flanges

  BRepBody thick = kernel->make_box(lx_thick, ly, h_thick, {0.0, 0.0, 0.0}, "thick_sec");
  BRepBody thin = kernel->make_box(lx_thin, ly, h_thin, {lx_thick, 0.0, 0.0}, "thin_sec");
  BRepBody flange_lo = kernel->make_box(lx_thick + lx_thin, wall_t, wall_h, {0.0, 0.0, 0.0}, "flange_lo");
  BRepBody flange_hi =
      kernel->make_box(lx_thick + lx_thin, wall_t, wall_h, {0.0, ly - wall_t, 0.0}, "flange_hi");

  BRepBody enc = kernel->boolean_op(thick, thin, BooleanOp::Union, "stepped_base");
  enc = kernel->boolean_op(enc, flange_lo, BooleanOp::Union, "enc_1");
  enc = kernel->boolean_op(enc, flange_hi, BooleanOp::Union, "electronic_enclosure");

  BoundingBox gate_box;
  gate_box.min_pt = Vec3{-1e-5, 0.008, -1e-5};
  gate_box.max_pt = Vec3{1e-5, 0.024, h_thick + 1e-5};
  kernel->tag_faces_by_box(enc, gate_box, "gate");
  BoundingBox thin_top;
  thin_top.min_pt = Vec3{lx_thick + 1e-4, wall_t + 1e-4, h_thin - 1e-5};
  thin_top.max_pt = Vec3{lx_thick + lx_thin - 1e-4, ly - wall_t - 1e-4, h_thin + 1e-5};
  kernel->tag_faces_by_box(enc, thin_top, "thin_zone");

  TessellationParams tp;
  tp.max_edge_length = 0.011;
  SurfaceMesh surf = kernel->tessellate(enc, tp);
  REQUIRE(surf.is_watertight());

  const Real interior_y = ly - 2.0 * wall_t;
  const Real exact_vol =
      2.0 * (lx_thick + lx_thin) * wall_t * wall_h +
      interior_y * (lx_thick * h_thick + lx_thin * h_thin);
  REQUIRE(surf.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-9));

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.25;
  params.max_thickness_ratio = 0.35;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

  verify_blm_torture_invariants(vol, rep, exact_vol, 1e-7);
  REQUIRE(rep.min_wall_thickness <= 0.00125);
  REQUIRE(rep.max_wall_thickness >= 0.0039);
  REQUIRE(vol.patch_id("gate") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("gate")].faces.empty());
  REQUIRE(vol.patch_id("thin_zone") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("thin_zone")].faces.empty());
}

TEST_CASE("Ugly-CAD Torture #5: Corrupted dirty STL (jitter, 50% flipped normals, non-manifold fins, micro-slivers)", "[parity][cad][blm][ugly][dirty]") {
  auto kernel = create_default_brep_kernel();
  const Real lx = 0.044, ly = 0.030, h_base = 0.0026, h_rib = 0.0016, rib_h = 0.0070;
  BRepBody part = kernel->make_ribbed_plate(lx, ly, h_base, h_rib, rib_h, 1, "dirty_rib_part");
  BoundingBox gate_box;
  gate_box.min_pt = Vec3{-1e-5, 0.008, -1e-5};
  gate_box.max_pt = Vec3{1e-5, 0.022, h_base + 1e-5};
  kernel->tag_faces_by_box(part, gate_box, "gate");

  TessellationParams tp;
  tp.max_edge_length = 0.012;
  SurfaceMesh clean = kernel->tessellate(part, tp);
  REQUIRE(clean.is_watertight());
  const Real exact_vol = lx * ly * h_base + h_rib * ly * rib_h;
  REQUIRE(clean.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-9));

  // Step A: Inject genuine high-aspect-ratio micro-sliver triangles by splitting 4 manifold
  // edges at t = 0.01 (producing ~100:1 sliver triangles) BEFORE corrupting into an STL soup!
  SurfaceMesh with_slivers = clean;
  {
    int splits_done = 0;
    for (int attempt = 0; attempt < 20 && splits_done < 4; ++attempt) {
      const auto& tris = with_slivers.triangles();
      const auto& verts = with_slivers.vertices();
      // Find two adjacent coplanar triangles sharing a long interior edge on a flat face.
      std::unordered_map<uint64_t, std::vector<Index>> e2t;
      for (Index ti = 0; ti < with_slivers.num_triangles(); ++ti) {
        const auto& t = tris[ti];
        for (auto [u, v] : std::array<std::pair<Index, Index>, 3>{{{t.v0, t.v1}, {t.v1, t.v2}, {t.v2, t.v0}}}) {
          const uint64_t key = (static_cast<uint64_t>(std::min(u, v)) << 32) | std::max(u, v);
          e2t[key].push_back(ti);
        }
      }
      bool split_one = false;
      for (const auto& [key, inc] : e2t) {
        if (inc.size() != 2) continue;
        const Index a = static_cast<Index>(key >> 32);
        const Index b = static_cast<Index>(key & 0xffffffffULL);
        if (norm(verts[b] - verts[a]) < 0.008) continue;
        if (dot(with_slivers.triangle_normal(inc[0]), with_slivers.triangle_normal(inc[1])) < 0.999) {
          continue;
        }
        // Split edge (a, b) at t = 0.01 near a -> injects micro-sliver triangles!
        const Vec3 p_sliver = verts[a] + 0.01 * (verts[b] - verts[a]);
        const Index vs = with_slivers.add_vertex(p_sliver);

        auto split_tri = [&](Index ti) {
          const SurfaceTriangle orig = with_slivers.triangles()[ti];
          Index v_opp = -1;
          // Preserve orientation: find directed order of (a,b) in orig.
          const std::array<Index, 3> tv = {orig.v0, orig.v1, orig.v2};
          for (int e = 0; e < 3; ++e) {
            const Index u0 = tv[e], u1 = tv[(e + 1) % 3], u2 = tv[(e + 2) % 3];
            if ((u0 == a && u1 == b) || (u0 == b && u1 == a)) {
              v_opp = u2;
              with_slivers.triangles()[ti] = SurfaceTriangle{u0, vs, v_opp, orig.face_tag};
              with_slivers.add_triangle(vs, u1, v_opp, orig.face_tag);
              break;
            }
          }
        };
        split_tri(inc[0]);
        split_tri(inc[1]);
        ++splits_done;
        split_one = true;
        break;
      }
      if (!split_one) break;
    }
    REQUIRE(splits_done >= 2);
    REQUIRE(with_slivers.is_watertight());
  }

  // Step B: Corrupt into a genuinely ugly STL soup:
  //   - Unshared per-triangle vertices with deterministic micron jitter (+-1.5e-6 m)
  //   - 50% randomly flipped triangle normals
  //   - Duplicate faces (same & opposite orientation) + degenerate triangles
  //   - Non-manifold dangling fin triangles attached to existing manifold edges!
  SurfaceMesh dirty;
  for (const auto& tname : with_slivers.tag_names()) dirty.register_tag(tname);

  std::mt19937 rng(20261222);
  std::uniform_real_distribution<Real> jitter(-1.5e-6, 1.5e-6);
  std::bernoulli_distribution flip_coin(0.5);

  for (Index ti = 0; ti < with_slivers.num_triangles(); ++ti) {
    const auto& t = with_slivers.triangles()[ti];
    const Index v0 = dirty.add_vertex(with_slivers.vertices()[t.v0] + Vec3{jitter(rng), jitter(rng), jitter(rng)});
    const Index v1 = dirty.add_vertex(with_slivers.vertices()[t.v1] + Vec3{jitter(rng), jitter(rng), jitter(rng)});
    const Index v2 = dirty.add_vertex(with_slivers.vertices()[t.v2] + Vec3{jitter(rng), jitter(rng), jitter(rng)});
    if (flip_coin(rng)) {
      dirty.add_triangle(v0, v2, v1, t.face_tag);  // flipped!
    } else {
      dirty.add_triangle(v0, v1, v2, t.face_tag);
    }
    // Inject exact duplicate + opposing-orientation duplicate faces on every 15th triangle.
    if (ti % 15 == 0) {
      dirty.add_triangle(v0, v1, v2, t.face_tag);
      dirty.add_triangle(v0, v2, v1, t.face_tag);
    }
  }
  // Inject degenerate zero-area triangles.
  const Index d0 = dirty.add_vertex(Vec3{0.01, 0.01, 0.0});
  const Index d1 = dirty.add_vertex(Vec3{0.01, 0.01, 0.0});
  const Index d2 = dirty.add_vertex(Vec3{0.02, 0.01, 0.0});
  dirty.add_triangle(d0, d1, d2, 0);
  dirty.add_triangle(d0, d0, d2, 0);

  // Inject 3 non-manifold dangling fin triangles hanging off real manifold edges!
  for (int f = 0; f < 3; ++f) {
    const auto& t = with_slivers.triangles()[f * 7];
    const Index fv0 = dirty.add_vertex(with_slivers.vertices()[t.v0]);
    const Index fv1 = dirty.add_vertex(with_slivers.vertices()[t.v1]);
    const Vec3 mid = 0.5 * (with_slivers.vertices()[t.v0] + with_slivers.vertices()[t.v1]);
    const Index fv2 = dirty.add_vertex(mid + Vec3{0.0, 0.0, 0.004});
    dirty.add_triangle(fv0, fv1, fv2, 0);
  }

  REQUIRE_FALSE(dirty.is_watertight());

  // Pass the corrupted dirty STL DIRECTLY into BLMMesher::generate() with zero manual pre-healing!
  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.25;
  params.max_thickness_ratio = 0.35;
  params.enable_dirty_surface_healing = true;
  params.enable_sliver_healing = true;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(dirty, params, &rep);

  REQUIRE(rep.num_repaired_dirty_faces > 0);
  REQUIRE(rep.num_collapsed_sliver_edges >= 2);
  verify_blm_torture_invariants(vol, rep, exact_vol, 5e-4);
  REQUIRE(vol.patch_id("gate") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("gate")].faces.empty());
  REQUIRE(vol.patch_id("rib_wall") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("rib_wall")].faces.empty());
}

TEST_CASE("CAD-level reverse-warpage morphing (RBF exact linear reproduction + smooth G1 compensation)", "[parity][cad][morph]") {
  UsdBRepAdapter adapter;
  const Real lx = 0.060, ly = 0.040, H = 0.0024;
  BRepBody plate = adapter.make_plate(lx, ly, H, "warped_plate");
  BoundingBox gate_box;
  gate_box.min_pt = Vec3{-1e-5, 0.015, -1e-5};
  gate_box.max_pt = Vec3{1e-5, 0.025, H + 1e-5};
  adapter.tag_faces_by_box(plate, gate_box, "gate");

  TessellationParams tp;
  tp.max_edge_length = 0.010;
  SurfaceMesh base_mesh = adapter.tessellate(plate, tp);

  SECTION("Exact uniform thermal shrinkage compensation") {
    // 1.5% uniform shrinkage u_warp(x) = -0.015 * x => compensated cavity expands by +1.5%!
    const Real shrink = 0.015;
    std::vector<Vec3> samples;
    std::vector<Vec3> warpage;
    for (Index i = 0; i < base_mesh.num_vertices(); i += 2) {
      const Vec3& p = base_mesh.vertices()[i];
      samples.push_back(p);
      warpage.push_back((-shrink) * p);
    }

    WarpageMorphOptions opts;
    opts.compensation_factor = 1.0;
    WarpageMorphReport mrep;
    BRepBody comp = morph_brep_for_warpage_compensation(plate, samples, warpage, opts, &mrep, tp);

    REQUIRE(comp.valid());
    REQUIRE(mrep.num_morphed_points == base_mesh.num_vertices());
    REQUIRE(mrep.rms_sample_fit_error < 1e-9);
    REQUIRE(mrep.g1_continuous);
    REQUIRE(mrep.max_g1_normal_deviation_deg < 1e-6);

    const Real scale = 1.0 + shrink;
    const Real expected_vol = (lx * ly * H) * scale * scale * scale;
    REQUIRE(mrep.post_morph_volume == Catch::Approx(expected_vol).epsilon(1e-6));
    REQUIRE(comp.bbox.max_pt.x == Catch::Approx(lx * scale).epsilon(1e-6));
  }

  SECTION("Nonlinear parabolic bow warpage compensation stays G1-smooth, watertight, and BLM-meshable") {
    // Parabolic Z-bow warpage u_z(x, y) = 0.6mm * ((x/lx - 0.5)^2 - (y/ly - 0.5)^2)
    std::vector<Vec3> samples;
    std::vector<Vec3> warpage;
    for (int ix = 0; ix <= 4; ++ix) {
      for (int iy = 0; iy <= 3; ++iy) {
        const Real x = (lx * ix) / 4.0;
        const Real y = (ly * iy) / 3.0;
        const Real ux = x / lx - 0.5;
        const Real uy = y / ly - 0.5;
        const Real uz = 0.0006 * (ux * ux - uy * uy);
        samples.push_back(Vec3{x, y, 0.5 * H});
        warpage.push_back(Vec3{0.0, 0.0, uz});
      }
    }

    WarpageMorphOptions opts;
    opts.compensation_factor = 1.0;
    WarpageMorphReport mrep;
    BRepBody comp = adapter.morph_brep_for_warpage_compensation(plate, samples, warpage, opts, &mrep, tp);
    REQUIRE(comp.valid());
    REQUIRE(mrep.max_applied_displacement > 1e-4);
    REQUIRE(mrep.rms_sample_fit_error < 1e-6);
    REQUIRE(mrep.g1_continuous);

    SurfaceMesh comp_surf = adapter.tessellate(comp, tp);
    REQUIRE(comp_surf.is_watertight());
    REQUIRE(comp_surf.tag_id("gate") >= 0);

    // End-to-end verification: mesh the reverse-compensated B-Rep directly with BLMMesher!
    BLMMesher mesher;
    BLMParams bparams;
    bparams.num_layers = 3;
    bparams.growth_ratio = 1.25;
    BLMReport brep;
    mesh::HybridMesh vol = mesher.generate(comp_surf, bparams, &brep);
    verify_blm_torture_invariants(vol, brep, comp_surf.signed_volume(), 1e-7);
    REQUIRE(vol.patch_id("gate") >= 0);
    REQUIRE(!vol.patches()[vol.patch_id("gate")].faces.empty());
  }
}
