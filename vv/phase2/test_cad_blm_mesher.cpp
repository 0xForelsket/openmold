#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/cad/brep_kernel.hpp>
#include <openmold/cad/surface_mesh.hpp>
#include <openmold/cad/usd_brep_adapter.hpp>
#include <openmold/io/vtk_xdmf_writer.hpp>
#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesher/blm_mesher.hpp>
#include <openmold/mesher/external_importers.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace openmold;
using namespace openmold::cad;
using namespace openmold::mesher;

namespace {

std::filesystem::path make_temp_dir() {
  auto dir = std::filesystem::temp_directory_path() / "openmold_phase2_cad_mesher_tests";
  std::filesystem::create_directories(dir);
  return dir;
}

}  // namespace

TEST_CASE("SurfaceMesh STL (ASCII+binary), OBJ, and USDA round-trip with face tags", "[phase2][cad][io]") {
  auto kernel = create_default_brep_kernel();
  // Create a 80mm x 50mm x 2.5mm plate with explicit gate, parting, and wall face tags.
  BRepBody plate = kernel->make_plate(0.080, 0.050, 0.0025, "test_plate");
  BoundingBox gate_box;
  gate_box.min_pt = Vec3{-1e-5, 0.015, -1e-5};
  gate_box.max_pt = Vec3{1e-5, 0.035, 0.0026};
  kernel->tag_faces_by_box(plate, gate_box, "gate");

  TessellationParams tp;
  tp.max_edge_length = 0.015;
  SurfaceMesh orig = kernel->tessellate(plate, tp);

  REQUIRE(orig.is_watertight());
  const Real exact_vol = 0.080 * 0.050 * 0.0025;
  REQUIRE(orig.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-10));
  REQUIRE(orig.tag_id("gate") >= 0);

  Index orig_gate_tris = 0;
  for (const auto& t : orig.triangles()) {
    if (t.face_tag == orig.tag_id("gate")) ++orig_gate_tris;
  }
  REQUIRE(orig_gate_tris > 0);

  const auto tmp = make_temp_dir();

  SECTION("ASCII STL round-trip preserves watertightness, volume, and face tags") {
    const std::string path = (tmp / "plate_ascii.stl").string();
    orig.write_stl_ascii(path);
    SurfaceMesh loaded = SurfaceMesh::read_stl(path, 1e-8);
    REQUIRE(loaded.is_watertight());
    REQUIRE(loaded.num_triangles() == orig.num_triangles());
    REQUIRE(loaded.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-6));
    const int32_t g_id = loaded.tag_id("gate");
    REQUIRE(g_id >= 0);
    Index loaded_gate_tris = 0;
    for (const auto& t : loaded.triangles()) {
      if (t.face_tag == g_id) ++loaded_gate_tris;
    }
    REQUIRE(loaded_gate_tris == orig_gate_tris);
  }

  SECTION("Binary STL round-trip preserves watertightness, volume, and face tags") {
    const std::string path = (tmp / "plate_bin.stl").string();
    orig.write_stl_binary(path);
    SurfaceMesh loaded = SurfaceMesh::read_stl(path, 1e-6);
    REQUIRE(loaded.is_watertight());
    REQUIRE(loaded.num_triangles() == orig.num_triangles());
    REQUIRE(loaded.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-5));
    const int32_t orig_gid = orig.tag_id("gate");
    Index loaded_gate_tris = 0;
    for (const auto& t : loaded.triangles()) {
      if (t.face_tag == orig_gid) ++loaded_gate_tris;
    }
    REQUIRE(loaded_gate_tris == orig_gate_tris);
  }

  SECTION("OBJ round-trip preserves vertices, topology, volume, and named face tags") {
    const std::string path = (tmp / "plate.obj").string();
    orig.write_obj(path);
    SurfaceMesh loaded = SurfaceMesh::read_obj(path);
    REQUIRE(loaded.is_watertight());
    REQUIRE(loaded.num_vertices() == orig.num_vertices());
    REQUIRE(loaded.num_triangles() == orig.num_triangles());
    REQUIRE(loaded.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-10));
    const int32_t g_id = loaded.tag_id("gate");
    REQUIRE(g_id >= 0);
    Index loaded_gate_tris = 0;
    for (const auto& t : loaded.triangles()) {
      if (t.face_tag == g_id) ++loaded_gate_tris;
    }
    REQUIRE(loaded_gate_tris == orig_gate_tris);
  }

  SECTION("OpenUSD .usda UsdGeomMesh round-trip preserves topology, volume, and GeomSubset tags") {
    const std::string path = (tmp / "plate.usda").string();
    orig.write_usda(path, "InjectionPlate");
    SurfaceMesh loaded = SurfaceMesh::read_usda(path);
    REQUIRE(loaded.is_watertight());
    REQUIRE(loaded.num_vertices() == orig.num_vertices());
    REQUIRE(loaded.num_triangles() == orig.num_triangles());
    REQUIRE(loaded.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-10));
    const int32_t g_id = loaded.tag_id("gate");
    REQUIRE(g_id >= 0);
    Index loaded_gate_tris = 0;
    for (const auto& t : loaded.triangles()) {
      if (t.face_tag == g_id) ++loaded_gate_tris;
    }
    REQUIRE(loaded_gate_tris == orig_gate_tris);

    // Also test loading through UsdBRepAdapter::load_usd
    BRepBody usd_body = kernel->load_usd(path);
    REQUIRE(usd_body.valid());
    SurfaceMesh from_adapter = kernel->tessellate(usd_body);
    REQUIRE(from_adapter.is_watertight());
    REQUIRE(from_adapter.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-10));
  }
}

TEST_CASE("SurfaceMesh healing repairs unwelded vertices, degenerates, and inverted normals", "[phase2][cad][heal]") {
  auto kernel = create_default_brep_kernel();
  TessellationParams tp;
  tp.max_edge_length = 0.02;
  SurfaceMesh clean = kernel->tessellate(kernel->make_box(0.04, 0.03, 0.01), tp);
  const Real exact_vol = 0.04 * 0.03 * 0.01;

  // Build a corrupted soup: duplicate every triangle's vertices with tiny jitter,
  // flip half the triangles, and inject degenerate triangles.
  SurfaceMesh soup;
  for (Index ti = 0; ti < clean.num_triangles(); ++ti) {
    const auto& t = clean.triangles()[ti];
    const Vec3 j{((ti % 3) - 1) * 1e-8, ((ti % 5) - 2) * 1e-8, 0.0};
    Index v0 = soup.add_vertex(clean.vertices()[t.v0] + j);
    Index v1 = soup.add_vertex(clean.vertices()[t.v1] - j);
    Index v2 = soup.add_vertex(clean.vertices()[t.v2]);
    if (ti % 2 == 0) {
      soup.add_triangle(v0, v2, v1, t.face_tag);  // deliberately inverted!
    } else {
      soup.add_triangle(v0, v1, v2, t.face_tag);
    }
  }
  // Inject degenerate zero-area triangles.
  Index d0 = soup.add_vertex(Vec3{0.01, 0.01, 0.0});
  Index d1 = soup.add_vertex(Vec3{0.01, 0.01, 0.0});
  Index d2 = soup.add_vertex(Vec3{0.02, 0.01, 0.0});
  soup.add_triangle(d0, d1, d2, 0);
  soup.add_triangle(d0, d0, d2, 0);

  REQUIRE_FALSE(soup.is_watertight());
  HealingReport rep = soup.heal(1e-6);

  REQUIRE(rep.welded_vertices > 0);
  REQUIRE(rep.removed_degenerate_triangles >= 2);
  REQUIRE(rep.flipped_triangles > 0);
  REQUIRE(rep.is_manifold);
  REQUIRE(rep.is_watertight);
  REQUIRE(rep.open_boundary_edges == 0);
  REQUIRE(rep.non_manifold_edges == 0);
  REQUIRE(rep.signed_volume == Catch::Approx(exact_vol).epsilon(1e-5));
}

TEST_CASE("BVH wall-thickness estimator H(x) accuracy < 1% on plates and ribbed parts", "[phase2][cad][bvh]") {
  auto kernel = create_default_brep_kernel();
  TessellationParams tp;
  tp.max_edge_length = 0.010;

  SECTION("Flat thin-walled plate H = 2.2mm") {
    const Real H_true = 0.0022;
    SurfaceMesh plate = kernel->tessellate(kernel->make_plate(0.080, 0.050, H_true), tp);
    const auto tri_h = plate.estimate_wall_thickness_triangles();

    int checked = 0;
    Real max_rel_err = 0.0;
    for (Index ti = 0; ti < plate.num_triangles(); ++ti) {
      const Vec3 n = plate.triangle_normal(ti);
      if (std::abs(n.z) > 0.99) {
        const Real rel_err = std::abs(tri_h[ti] - H_true) / H_true;
        max_rel_err = std::max(max_rel_err, rel_err);
        ++checked;
      }
    }
    REQUIRE(checked > 0);
    REQUIRE(max_rel_err < 0.01);  // strictly < 1% (practically < 1e-6!)
  }

  SECTION("Ribbed plate: base H_base = 2.4mm and rib H_rib = 1.4mm") {
    const Real H_base = 0.0024;
    const Real H_rib = 0.0014;
    const Real rib_h = 0.010;
    BRepBody ribbed = kernel->make_ribbed_plate(0.080, 0.040, H_base, H_rib, rib_h, 1);
    SurfaceMesh mesh = kernel->tessellate(ribbed, tp);
    REQUIRE(mesh.is_watertight());
    const Real exact_vol = 0.080 * 0.040 * H_base + H_rib * 0.040 * rib_h;
    REQUIRE(mesh.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-10));

    const auto tri_h = mesh.estimate_wall_thickness_triangles();
    int base_checked = 0, rib_checked = 0;
    Real max_base_err = 0.0, max_rib_err = 0.0;

    for (Index ti = 0; ti < mesh.num_triangles(); ++ti) {
      const Vec3 n = mesh.triangle_normal(ti);
      const Vec3 c = mesh.triangle_centroid(ti);
      // Base top wall away from the central rib (x in [0.0393, 0.0407])
      if (n.z > 0.99 && std::abs(c.z - H_base) < 1e-6 && std::abs(c.x - 0.040) > 0.002) {
        max_base_err = std::max(max_base_err, std::abs(tri_h[ti] - H_base) / H_base);
        ++base_checked;
      }
      // Rib vertical sidewalls (normal +-x, z > H_base)
      if (std::abs(n.x) > 0.99 && c.z > H_base + 1e-6) {
        max_rib_err = std::max(max_rib_err, std::abs(tri_h[ti] - H_rib) / H_rib);
        ++rib_checked;
      }
    }
    REQUIRE(base_checked > 0);
    REQUIRE(rib_checked > 0);
    REQUIRE(max_base_err < 0.01);
    REQUIRE(max_rib_err < 0.01);
  }
}

TEST_CASE("BRep mold-cavity subtraction and cylinder tessellation", "[phase2][cad][boolean]") {
  auto kernel = create_default_brep_kernel();
  TessellationParams tp;
  tp.max_edge_length = 0.02;

  // Mold steel block [0, 0.12] x [0, 0.10] x [0, 0.06] minus interior part cavity.
  BRepBody block = kernel->make_box(0.12, 0.10, 0.06, {0.0, 0.0, 0.0}, "mold_block");
  BRepBody part = kernel->make_box(0.06, 0.04, 0.004, {0.03, 0.03, 0.028}, "part_cavity");
  BRepBody mold = kernel->subtract_mold_cavity(block, part, "mold_with_cavity");

  SurfaceMesh mold_surf = kernel->tessellate(mold, tp);
  REQUIRE(mold_surf.is_watertight());
  const Real expected_vol = (0.12 * 0.10 * 0.06) - (0.06 * 0.04 * 0.004);
  REQUIRE(mold_surf.signed_volume() == Catch::Approx(expected_vol).epsilon(1e-9));
  REQUIRE(mold_surf.tag_id("cavity_wall") >= 0);
  REQUIRE(mold_surf.tag_id("mold_exterior") >= 0);

  // Also test cylindrical solid tessellation and mold subtraction with cylinder cavity.
  BRepBody cyl = kernel->make_cylinder(0.015, 0.030, {0.06, 0.05, 0.015}, {0.0, 0.0, 1.0}, "cyl");
  SurfaceMesh cyl_surf = kernel->tessellate(cyl, tp);
  REQUIRE(cyl_surf.is_watertight());
  const Real cyl_vol_exact = 3.14159265358979323846 * 0.015 * 0.015 * 0.030;
  REQUIRE(cyl_surf.signed_volume() == Catch::Approx(cyl_vol_exact).epsilon(0.01));
}

TEST_CASE("Custom Apache-2.0 BLM Mesher on thin-walled plate", "[phase2][mesher][blm]") {
  auto kernel = create_default_brep_kernel();
  const Real lx = 0.060, ly = 0.040, thickness = 0.0024;
  BRepBody plate = kernel->make_plate(lx, ly, thickness, "thin_plate");
  BoundingBox gate_box;
  gate_box.min_pt = Vec3{-1e-5, 0.015, -1e-5};
  gate_box.max_pt = Vec3{1e-5, 0.025, thickness + 1e-5};
  kernel->tag_faces_by_box(plate, gate_box, "gate");

  TessellationParams tp;
  tp.max_edge_length = 0.015;
  SurfaceMesh surf = kernel->tessellate(plate, tp);
  REQUIRE(surf.is_watertight());

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.25;
  params.max_thickness_ratio = 0.35;
  params.seed_medial_core_points = true;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

  REQUIRE(rep.num_prism_cells == params.num_layers * surf.num_triangles());
  REQUIRE(rep.num_tet_cells > 0);
  REQUIRE(rep.num_inverted_elements == 0);
  REQUIRE(rep.max_blm_to_thickness_ratio <= 0.35 + 1e-12);
  REQUIRE(vol.min_cell_volume() > 0.0);
  REQUIRE(vol.total_volume() == Catch::Approx(lx * ly * thickness).epsilon(1e-10));
  REQUIRE(vol.max_divergence_closure_error() < 1e-12);

  // Verify exact boundary patch preservation from CAD surface tags.
  const int32_t gate_pid = vol.patch_id("gate");
  REQUIRE(gate_pid >= 0);
  REQUIRE(!vol.patches()[gate_pid].faces.empty());
  REQUIRE(vol.patch_id("top_wall") >= 0);
  REQUIRE(vol.patch_id("bottom_wall") >= 0);
}

TEST_CASE("Custom Apache-2.0 BLM Mesher on ribbed L-bracket", "[phase2][mesher][blm]") {
  auto kernel = create_default_brep_kernel();
  const Real leg1 = 0.040, leg2 = 0.032, width = 0.028, t = 0.0024;
  const Real rib_t = 0.0016, rib_h = 0.012;
  BRepBody bracket = kernel->make_l_bracket(leg1, leg2, width, t, rib_t, rib_h, "ribbed_l_bracket");

  TessellationParams tp;
  tp.max_edge_length = 0.014;
  SurfaceMesh surf = kernel->tessellate(bracket, tp);
  REQUIRE(surf.is_watertight());

  const Real exact_vol =
      leg1 * width * t + (leg2 - t) * width * t + rib_h * rib_h * rib_t;
  REQUIRE(surf.signed_volume() == Catch::Approx(exact_vol).epsilon(1e-10));

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.2;
  params.max_thickness_ratio = 0.35;
  params.seed_medial_core_points = true;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

  REQUIRE(rep.num_prism_cells == params.num_layers * surf.num_triangles());
  REQUIRE(rep.num_tet_cells > 0);
  REQUIRE(rep.num_inverted_elements == 0);
  REQUIRE(rep.max_blm_to_thickness_ratio <= 0.35 + 1e-12);
  REQUIRE(vol.min_cell_volume() > 0.0);
  REQUIRE(vol.total_volume() == Catch::Approx(exact_vol).epsilon(1e-9));
  REQUIRE(vol.max_divergence_closure_error() < 1e-12);
  REQUIRE(vol.patch_id("rib_wall") >= 0);
  REQUIRE(!vol.patches()[vol.patch_id("rib_wall")].faces.empty());
}

TEST_CASE("Custom BLM Mesher from matched thin-wall shell pair", "[phase2][mesher][blm]") {
  SurfaceMesh bot, top;
  const int nx = 5, ny = 4;
  const Real lx = 0.050, ly = 0.040, h = 0.002;
  for (int j = 0; j <= ny; ++j) {
    for (int i = 0; i <= nx; ++i) {
      const Real x = (lx * i) / nx;
      const Real y = (ly * j) / ny;
      bot.add_vertex(Vec3{x, y, 0.0});
      top.add_vertex(Vec3{x, y, h});
    }
  }
  auto vid = [&](int i, int j) -> Index { return j * (nx + 1) + i; };
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      bot.add_triangle(vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), 0);
      bot.add_triangle(vid(i, j), vid(i + 1, j + 1), vid(i, j + 1), 0);
      top.add_triangle(vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), 0);
      top.add_triangle(vid(i, j), vid(i + 1, j + 1), vid(i, j + 1), 0);
    }
  }

  BLMMesher mesher;
  BLMParams params;
  params.num_layers = 3;
  params.growth_ratio = 1.25;
  params.max_thickness_ratio = 0.35;
  params.split_core_prisms_to_tets = true;

  BLMReport rep;
  mesh::HybridMesh vol = mesher.generate_from_shell_pair(bot, top, params, &rep);

  REQUIRE(rep.num_prism_cells == 2 * params.num_layers * bot.num_triangles());
  REQUIRE(rep.num_tet_cells == 3 * bot.num_triangles());
  REQUIRE(rep.num_inverted_elements == 0);
  REQUIRE(rep.max_blm_to_thickness_ratio <= 0.35 + 1e-12);
  REQUIRE(vol.min_cell_volume() > 0.0);
  REQUIRE(vol.total_volume() == Catch::Approx(lx * ly * h).epsilon(1e-12));
  REQUIRE(vol.max_divergence_closure_error() < 1e-12);
}

TEST_CASE("Native Gmsh .msh v2.2 and v4.1 importers preserve all cell types, volume, and patches", "[phase2][mesher][gmsh]") {
  // Construct a conformal 4-element hybrid mesh on [0, 2] x [0, 1] x [0, 1] (total volume = 2.0):
  //   - Hex on [0, 1] x [0, 1] x [0, 1]           (vol = 1.0)
  //   - Pyramid on x=1 quad with apex (1.5, 0.5, 0.5)? Better: conformal [1, 2] split into:
  //     Split cube [1, 2] x [0, 1] x [0, 1] into 2 prisms along diagonal (y=0,z=0)-(y=1,z=1):
  //     Even better: test ALL 4 cell types (Hex + Prism + Pyramid + Tet) conformally!
  //     Domain [0, 2] x [0, 1] x [0, 1]:
  //       Left half [0,1]^3: 1 Hex (vol = 1.0)
  //       Right half [1,2]x[0,1]^2:
  //         Apex A = (1.5, 0.5, 0.5) inside right cube!
  //         Actually: 1 Pyramid with base on x=1 quad (1,0,0)-(1,1,0)-(1,1,1)-(1,0,1) and apex (2,0.5,0.5) -> vol = 1/3
  //         Plus 4 side pyramids? Simpler:
  //         Left [0,1]^3: 1 Hex (vol = 1.0)
  //         Middle [1,2]x[0,1]^2: 2 Prisms (vol = 0.5 + 0.5 = 1.0)
  //         Right [2,3]x[0,1]^2: 1 Pyramid (base x=2 quad, apex (3,0,0), vol = 1/3)
  //                              + 2 Tets filling remaining half of [2,3]x[0,1]^2 (vol = 1/3 + 1/3? Wait:
  //                              Pyramid base (x=2 quad: 4 nodes) + apex (3,1,1) = vol 1/3;
  //                              Remaining 4 corners at x=3: (3,0,0),(3,1,0),(3,1,1),(3,0,1):
  //                              Wait: cube [2,3]x[0,1]^2 decomposes cleanly into 3 pyramids around apex (3,1,1):
  //                                Pyr1: base x=2 quad (8,9,10,11) -> apex (3,1,1) [vol=1/3]
  //                                Pyr2: base y=0 quad (8,12,15,11) -> apex (3,1,1) [split into 2 tets! vol=1/6+1/6]
  //                                Pyr3: base z=0 quad (8,9,13,12) -> apex (3,1,1) [split into 2 tets! vol=1/6+1/6]
  //                              Check: Pyr1 (1 Pyramid) + 4 Tets = EXACT volume 1.0, ZERO hanging nodes,
  //                              ALL 4 cell types (Hex, Prism, Pyramid, Tet) in ONE conformal mesh, total vol = 3.0!
  // Let's verify node numbering!
  // x=0: n1(0,0,0), n2(0,1,0), n3(0,1,1), n4(0,0,1)
  // x=1: n5(1,0,0), n6(1,1,0), n7(1,1,1), n8(1,0,1)
  // x=2: n9(2,0,0), n10(2,1,0), n11(2,1,1), n12(2,0,1)
  // x=3: n13(3,0,0), n14(3,1,0), n15(3,1,1), n16(3,0,1)
  //
  // Check shared face at x=1 (n5,n6,n7,n8):
  //   Hex uses quad (n5,n6,n7,n8).
  //   Middle [1,2]: Prism1 bottom=(n5,n9,n10) top=(n8,n12,n11)? Wait: Prism extruded along +z!
  //     Bottom z=0 triangles: (n5,n9,n10) and (n5,n10,n6).
  //     Top z=1 triangles:    (n8,n12,n11) and (n8,n11,n7).
  //     Lateral quad at x=1: (n5,n6,n7,n8) — MATCHES Hex quad EXACTLY!
  //     Lateral quad at x=2: (n9,n10,n11,n12) — MATCHES Pyramid1 base quad EXACTLY!
  //   Right [2,3] around apex n15=(3,1,1):
  //     Pyramid1: base x=2 quad (n9,n10,n11,n12), apex n15 (vol = 1/3)
  //     Tet1+Tet2: base y=0 quad (n9,n13,n16,n12) split along (n9,n16):
  //       Tet1: (n9, n13, n16, n15), Tet2: (n9, n16, n12, n15) (vol = 1/6 + 1/6 = 1/3)
  //     Tet3+Tet4: base z=0 quad (n9,n10,n14,n13) split along (n9,n14):
  //       Tet3: (n9, n10, n14, n15), Tet4: (n9, n14, n13, n15) (vol = 1/6 + 1/6 = 1/3)
  //     Shared faces between Pyr1, Tet1..4:
  //       Pyr1 side (n9,n12,n15) == Tet2 face (n9,n12,n15)!
  //       Pyr1 side (n9,n10,n15) == Tet3 face (n9,n10,n15)!
  //       Tet1 face (n9,n13,n15) == Tet4 face (n9,n13,n15)!
  //       Tet1 face (n9,n16,n15) == Tet2 face (n9,n16,n15)!
  //       Tet3 face (n9,n14,n15) == Tet4 face (n9,n14,n15)!
  //     100% CONFORMAL! Total volume = 1.0 + 1.0 + 1.0 = 3.0!

  SECTION("Gmsh v2.2 ASCII with Hex + Prism + Pyramid + Tet + Physical Surfaces") {
    const std::string msh_v2 = R"MSH($MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 10 "inlet_gate"
2 20 "mold_wall"
$EndPhysicalNames
$Nodes
16
1 0.0 0.0 0.0
2 0.0 1.0 0.0
3 0.0 1.0 1.0
4 0.0 0.0 1.0
5 1.0 0.0 0.0
6 1.0 1.0 0.0
7 1.0 1.0 1.0
8 1.0 0.0 1.0
9 2.0 0.0 0.0
10 2.0 1.0 0.0
11 2.0 1.0 1.0
12 2.0 0.0 1.0
13 3.0 0.0 0.0
14 3.0 1.0 0.0
15 3.0 1.0 1.0
16 3.0 0.0 1.0
$EndNodes
$Elements
11
1 3 2 10 1 1 2 3 4
2 3 2 20 2 1 5 6 2
3 2 2 20 3 5 9 10
4 5 2 100 1 1 5 6 2 4 8 7 3
5 6 2 100 1 5 9 10 8 12 11
6 6 2 100 1 5 10 6 8 11 7
7 7 2 100 1 9 10 11 12 15
8 4 2 100 1 9 13 16 15
9 4 2 100 1 9 16 12 15
10 4 2 100 1 9 10 14 15
11 4 2 100 1 9 14 13 15
$EndElements
)MSH";

    ImportedMeshInfo info;
    mesh::HybridMesh m = import_gmsh_msh_from_string(msh_v2, &info);
    REQUIRE(info.format == "gmsh_v2");
    REQUIRE(info.num_hexes == 1);
    REQUIRE(info.num_prisms == 2);
    REQUIRE(info.num_pyramids == 1);
    REQUIRE(info.num_tets == 4);
    REQUIRE(m.num_cells() == 8);
    REQUIRE(m.min_cell_volume() > 0.0);
    REQUIRE(m.total_volume() == Catch::Approx(3.0).epsilon(1e-12));
    REQUIRE(m.max_divergence_closure_error() < 1e-12);

    const int32_t gate_id = m.patch_id("inlet_gate");
    const int32_t wall_id = m.patch_id("mold_wall");
    REQUIRE(gate_id >= 0);
    REQUIRE(wall_id >= 0);
    REQUIRE(m.patches()[gate_id].faces.size() == 1);
    REQUIRE(m.patches()[wall_id].faces.size() == 2);
  }

  SECTION("Gmsh v4.1 ASCII with $Entities, $PhysicalNames, and mixed elements") {
    const std::string msh_v4 = R"MSH($MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
2
2 10 "inlet_gate"
2 20 "mold_wall"
$EndPhysicalNames
$Entities
0 0 2 1
1 0 0 0 0 1 1 1 10 0
2 0 0 0 2 1 0 1 20 0
1 0 0 0 3 1 1 0 0
$EndEntities
$Nodes
1 16 1 16
3 1 0 16
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
0.0 0.0 0.0
0.0 1.0 0.0
0.0 1.0 1.0
0.0 0.0 1.0
1.0 0.0 0.0
1.0 1.0 0.0
1.0 1.0 1.0
1.0 0.0 1.0
2.0 0.0 0.0
2.0 1.0 0.0
2.0 1.0 1.0
2.0 0.0 1.0
3.0 0.0 0.0
3.0 1.0 0.0
3.0 1.0 1.0
3.0 0.0 1.0
$EndNodes
$Elements
7 11 1 11
2 1 3 1
1 1 2 3 4
2 2 3 1
2 1 5 6 2
2 2 2 1
3 5 9 10
3 1 5 1
4 1 5 6 2 4 8 7 3
3 1 6 2
5 5 9 10 8 12 11
6 5 10 6 8 11 7
3 1 7 1
7 9 10 11 12 15
3 1 4 4
8 9 13 16 15
9 9 16 12 15
10 9 10 14 15
11 9 14 13 15
$EndElements
)MSH";

    const auto tmp = make_temp_dir();
    const std::string path = (tmp / "hybrid_v41.msh").string();
    {
      std::ofstream out(path);
      out << msh_v4;
    }

    ImportedMeshInfo info;
    mesh::HybridMesh m = import_gmsh_msh(path, &info);
    REQUIRE(info.format == "gmsh_v4");
    REQUIRE(info.num_hexes == 1);
    REQUIRE(info.num_prisms == 2);
    REQUIRE(info.num_pyramids == 1);
    REQUIRE(info.num_tets == 4);
    REQUIRE(m.num_cells() == 8);
    REQUIRE(m.min_cell_volume() > 0.0);
    REQUIRE(m.total_volume() == Catch::Approx(3.0).epsilon(1e-12));
    REQUIRE(m.max_divergence_closure_error() < 1e-12);

    const int32_t gate_id = m.patch_id("inlet_gate");
    const int32_t wall_id = m.patch_id("mold_wall");
    REQUIRE(gate_id >= 0);
    REQUIRE(wall_id >= 0);
    REQUIRE(m.patches()[gate_id].faces.size() == 1);
    REQUIRE(m.patches()[wall_id].faces.size() == 2);
  }
}

TEST_CASE("Native VTK XML .vtu round-trip compatibility with openmold::io::write_vtu", "[phase2][mesher][vtu]") {
  const Real lx = 0.08, ly = 0.05, lz = 0.003;
  mesh::HybridMesh orig = mesh::make_hybrid_blm_prism_tet_mesh(6, 4, 3, 2, lx, ly, lz, 1.25);

  std::vector<Real> p_vals(static_cast<size_t>(orig.num_cells()));
  std::vector<Real> t_vals(static_cast<size_t>(orig.num_cells()));
  for (Index c = 0; c < orig.num_cells(); ++c) {
    p_vals[c] = 1e6 * (1.0 - orig.host_cell_cx()[c] / lx);
    t_vals[c] = 520.0 + 10.0 * orig.host_cell_cz()[c] / lz;
  }

  const auto tmp = make_temp_dir();
  const std::string vtu_path = (tmp / "blm_roundtrip.vtu").string();
  io::write_vtu(vtu_path, orig, {{"pressure", p_vals}, {"temperature", t_vals}});

  struct BoxCtx {
    Real lx, ly, lz;
  } ctx{lx, ly, lz};
  auto box_classifier = [](const Vec3& c, const Vec3& /*n*/, void* ptr) -> int32_t {
    const auto* b = static_cast<const BoxCtx*>(ptr);
    if (c.z <= 1e-7 * b->lz) return 0;
    if (c.z >= b->lz - 1e-7 * b->lz) return 1;
    if (c.x <= 1e-7 * b->lx) return 2;
    return 3;
  };

  ImportedMeshInfo info;
  mesh::HybridMesh loaded = import_vtu(
      vtu_path, &info, {"z_min", "z_max", "gate", "side_wall"}, box_classifier, &ctx);

  REQUIRE(info.format == "vtu");
  REQUIRE(loaded.num_nodes() == orig.num_nodes());
  REQUIRE(loaded.num_cells() == orig.num_cells());
  REQUIRE(loaded.num_faces() == orig.num_faces());
  REQUIRE(loaded.min_cell_volume() > 0.0);
  REQUIRE(loaded.total_volume() == Catch::Approx(orig.total_volume()).epsilon(1e-10));
  REQUIRE(loaded.max_divergence_closure_error() < 1e-12);

  REQUIRE(info.num_prisms == 6 * 4 * 2 * 6);
  REQUIRE(info.num_tets == 6 * 4 * 2 * 2 * 3);
  REQUIRE(info.cell_fields.size() == 2);
  REQUIRE(info.cell_fields[0].name == "pressure");
  REQUIRE(info.cell_fields[1].name == "temperature");
  for (Index c = 0; c < orig.num_cells(); ++c) {
    REQUIRE(info.cell_fields[0].values[c] == Catch::Approx(p_vals[c]).epsilon(1e-7));
    REQUIRE(info.cell_fields[1].values[c] == Catch::Approx(t_vals[c]).epsilon(1e-7));
  }

  REQUIRE(loaded.patches()[loaded.patch_id("z_min")].faces.size() == 6 * 4 * 2);
  REQUIRE(loaded.patches()[loaded.patch_id("z_max")].faces.size() == 6 * 4 * 2);
  REQUIRE(!loaded.patches()[loaded.patch_id("gate")].faces.empty());
}

TEST_CASE("Custom BLM Mesher on ribbed plate and curved cylinder with VTU round-trip", "[phase2][mesher][blm][vtu]") {
  auto kernel = create_default_brep_kernel();
  BLMMesher mesher;

  SECTION("Ribbed plate with local thickness capping and VTU round-trip") {
    const Real lx = 0.050, ly = 0.030, h_base = 0.0024, h_rib = 0.0014, rib_h = 0.008;
    BRepBody ribbed = kernel->make_ribbed_plate(lx, ly, h_base, h_rib, rib_h, 1, "ribbed_plate");
    TessellationParams tp;
    tp.max_edge_length = 0.015;
    SurfaceMesh surf = kernel->tessellate(ribbed, tp);
    REQUIRE(surf.is_watertight());

    BLMParams params;
    params.num_layers = 3;
    params.growth_ratio = 1.25;
    params.max_thickness_ratio = 0.35;
    params.target_total_height = 0.0010;  // Exceeds 0.35 * 1.4mm = 0.49mm -> must cap!

    BLMReport rep;
    mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

    const Real exact_vol = lx * ly * h_base + h_rib * ly * rib_h;
    REQUIRE(rep.num_capped_vertices > 0);
    REQUIRE(rep.num_inverted_elements == 0);
    REQUIRE(rep.max_blm_to_thickness_ratio <= 0.35 + 1e-12);
    REQUIRE(vol.min_cell_volume() > 0.0);
    REQUIRE(vol.total_volume() == Catch::Approx(exact_vol).epsilon(1e-9));
    REQUIRE(vol.max_divergence_closure_error() < 1e-12);

    // Round-trip the custom BLM mesh through write_vtu -> import_vtu!
    const auto tmp = make_temp_dir();
    const std::string vtu_path = (tmp / "ribbed_plate_blm.vtu").string();
    io::write_vtu(vtu_path, vol);
    ImportedMeshInfo info;
    mesh::HybridMesh reloaded = import_vtu(vtu_path, &info);
    REQUIRE(reloaded.num_nodes() == vol.num_nodes());
    REQUIRE(reloaded.num_cells() == vol.num_cells());
    REQUIRE(reloaded.total_volume() == Catch::Approx(exact_vol).epsilon(1e-8));
    REQUIRE(reloaded.max_divergence_closure_error() < 1e-12);
  }

  SECTION("Curved cylinder with smoothed inward vertex normals") {
    const Real r = 0.010, h = 0.024;
    BRepBody cyl = kernel->make_cylinder(r, h, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, "boss_cyl");
    TessellationParams tp;
    tp.max_edge_length = 0.012;
    tp.cylinder_segments = 16;
    SurfaceMesh surf = kernel->tessellate(cyl, tp);
    REQUIRE(surf.is_watertight());

    BLMParams params;
    params.num_layers = 3;
    params.growth_ratio = 1.2;
    params.max_thickness_ratio = 0.30;

    BLMReport rep;
    mesh::HybridMesh vol = mesher.generate(surf, params, &rep);

    REQUIRE(rep.num_prism_cells == params.num_layers * surf.num_triangles());
    REQUIRE(rep.num_tet_cells > 0);
    REQUIRE(rep.num_inverted_elements == 0);
    REQUIRE(vol.min_cell_volume() > 0.0);
    REQUIRE(vol.total_volume() == Catch::Approx(surf.signed_volume()).epsilon(1e-9));
    REQUIRE(vol.max_divergence_closure_error() < 1e-12);
  }
}
