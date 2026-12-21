#pragma once

#include <openmold/io/vtk_xdmf_writer.hpp>
#include <openmold/mesh/mesh.hpp>

#include <string>
#include <vector>

namespace openmold::mesher {

struct ImportedMeshInfo {
  std::string format;
  Index num_tets{0};
  Index num_hexes{0};
  Index num_prisms{0};
  Index num_pyramids{0};
  Index num_surface_elements{0};
  std::vector<std::string> patch_names;
  std::vector<io::CellField> cell_fields;
};

/**
 * Native Apache-2.0 Gmsh .msh (v2.2 and v4.1 ASCII) importer -> finalized HybridMesh.
 * Supports 3D elements: Tet (4), Hex (5), Prism/Wedge (6), Pyramid (7),
 * and 2D physical surface groups (Tri 2, Quad 3) mapped to HybridMesh boundary patches.
 */
mesh::HybridMesh import_gmsh_msh(
    const std::string& filepath,
    ImportedMeshInfo* info = nullptr);

mesh::HybridMesh import_gmsh_msh_from_string(
    const std::string& content,
    ImportedMeshInfo* info = nullptr);

/**
 * Native Apache-2.0 VTK XML UnstructuredGrid (.vtu ASCII) importer -> finalized HybridMesh.
 * 100% round-trip compatible with openmold::io::write_vtu (Tet=10, Hex=12, Prism=13, Pyramid=14),
 * including CellData scalar fields and optional boundary patch classification.
 */
mesh::HybridMesh import_vtu(
    const std::string& filepath,
    ImportedMeshInfo* info = nullptr,
    const std::vector<std::string>& patch_names = {},
    mesh::HybridMesh::PatchClassifier classifier = nullptr,
    void* user_data = nullptr);

mesh::HybridMesh import_vtu_from_string(
    const std::string& content,
    ImportedMeshInfo* info = nullptr,
    const std::vector<std::string>& patch_names = {},
    mesh::HybridMesh::PatchClassifier classifier = nullptr,
    void* user_data = nullptr);

}  // namespace openmold::mesher
