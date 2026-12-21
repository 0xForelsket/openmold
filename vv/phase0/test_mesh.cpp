#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <openmold/mesh/blm_generators.hpp>
#include <openmold/mesh/mesh.hpp>

using namespace openmold;
using namespace openmold::mesh;

TEST_CASE("Hex mesh geometric integrity and divergence closure", "[mesh][tier1]") {
  auto m = make_box_hex_mesh(6, 5, 4, 0.12, 0.08, 0.02);
  REQUIRE(m.num_cells() == 6 * 5 * 4);
  REQUIRE(m.num_nodes() == 7 * 6 * 5);
  REQUIRE(m.num_patches() == 6);
  REQUIRE(m.total_volume() == Catch::Approx(0.12 * 0.08 * 0.02).epsilon(1e-12));
  REQUIRE(m.min_cell_volume() > 0.0);
  REQUIRE(m.max_divergence_closure_error() < 1e-13);

  // Verify 1D beam addition for runners/cooling channels
  m.add_beam(0, 1, 0.003, 0);
  m.add_beam(1, 2, 0.004, 1);
  REQUIRE(m.num_beams() == 2);
}

TEST_CASE("Conformal 6-tet Kuhn mesh geometric integrity", "[mesh][tier1]") {
  auto m = make_box_tet_mesh(4, 4, 3, 0.05, 0.04, 0.01);
  REQUIRE(m.num_cells() == 4 * 4 * 3 * 6);
  REQUIRE(m.total_volume() == Catch::Approx(0.05 * 0.04 * 0.01).epsilon(1e-12));
  REQUIRE(m.min_cell_volume() > 0.0);
  REQUIRE(m.max_divergence_closure_error() < 1e-13);
}

TEST_CASE("Thin-wall 50:1 BLM prism mesh geometric integrity", "[mesh][blm][tier1]") {
  // Plate 100mm x 100mm x 2mm with 4 graded prism layers per mold wall + 2 core layers.
  // dx = 5mm, smallest wall-normal prism dz < 0.1mm -> aspect ratio > 50:1.
  auto m = make_thin_wall_blm_prism_mesh(20, 20, 4, 2, 0.10, 0.10, 0.002, 1.3);
  REQUIRE(m.num_cells() == 20 * 20 * 2 * 10);
  REQUIRE(m.total_volume() == Catch::Approx(0.10 * 0.10 * 0.002).epsilon(1e-12));
  REQUIRE(m.min_cell_volume() > 0.0);
  REQUIRE(m.max_divergence_closure_error() < 1e-13);

  const int32_t zmin = m.patch_id("z_min");
  const int32_t zmax = m.patch_id("z_max");
  REQUIRE(zmin >= 0);
  REQUIRE(zmax >= 0);
  REQUIRE(static_cast<Index>(m.patches()[zmin].faces.size()) == 20 * 20 * 2);
  REQUIRE(static_cast<Index>(m.patches()[zmax].faces.size()) == 20 * 20 * 2);
}

TEST_CASE("Conformal hybrid BLM prism + tetrahedral core mesh integrity", "[mesh][blm][tier1]") {
  // 3 prism layers per wall + 2 tetrahedral core layers (each core prism split into 3 conformal tets).
  auto m = make_hybrid_blm_prism_tet_mesh(8, 6, 3, 2, 0.08, 0.06, 0.003, 1.25);
  const Index expected_prisms = 8 * 6 * 2 * 6;
  const Index expected_tets = 8 * 6 * 2 * 2 * 3;
  REQUIRE(m.num_cells() == expected_prisms + expected_tets);
  REQUIRE(m.total_volume() == Catch::Approx(0.08 * 0.06 * 0.003).epsilon(1e-12));
  REQUIRE(m.min_cell_volume() > 0.0);
  // Zero hanging nodes across prism-to-tet interfaces ensures exact divergence closure:
  REQUIRE(m.max_divergence_closure_error() < 1e-13);
}
