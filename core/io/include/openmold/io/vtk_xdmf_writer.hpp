#pragma once

#include <openmold/mesh/mesh.hpp>
#include <string>
#include <utility>
#include <vector>

namespace openmold::io {

struct CellField {
  std::string name;
  std::vector<Real> values;
};

/**
 * Writes a HybridMesh and optional cell-centered scalar fields to VTK XML UnstructuredGrid (.vtu)
 * format for direct inspection in ParaView.
 */
void write_vtu(
    const std::string& filepath,
    const mesh::HybridMesh& mesh,
    const std::vector<CellField>& cell_fields = {});

/**
 * Writes a HybridMesh and optional cell-centered scalar fields to XDMF + raw binary (.xdmf + .bin)
 * for high-throughput ParaView/VisIt visualization.
 */
void write_xdmf_binary(
    const std::string& prefix_path,
    const mesh::HybridMesh& mesh,
    const std::vector<CellField>& cell_fields = {});

}  // namespace openmold::io
