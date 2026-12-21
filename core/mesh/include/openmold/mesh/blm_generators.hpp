#pragma once

#include <openmold/mesh/mesh.hpp>

namespace openmold::mesh {

/**
 * Generates a structured 3D hexahedral box mesh [0, lx] x [0, ly] x [0, lz]
 * with 6 named boundary patches: x_min, x_max, y_min, y_max, z_min, z_max.
 */
HybridMesh make_box_hex_mesh(
    Index nx, Index ny, Index nz, Real lx, Real ly, Real lz);

/**
 * Generates a conformal 3D tetrahedral box mesh (6-tet Kuhn decomposition per hex cell).
 */
HybridMesh make_box_tet_mesh(
    Index nx, Index ny, Index nz, Real lx, Real ly, Real lz);

/**
 * Generates a thin-wall Boundary-Layer Mesh (BLM) using triangular prisms (wedges)
 * with geometric layer grading from both mold walls (z = 0 and z = thickness) toward the midplane.
 * Ideal for resolving high-aspect-ratio (50:1+) thin-wall shear heating and frozen skins.
 */
HybridMesh make_thin_wall_blm_prism_mesh(
    Index nx,
    Index ny,
    Index blm_layers_per_wall,
    Index core_layers,
    Real lx,
    Real ly,
    Real thickness,
    Real growth_ratio = 1.25);

/**
 * Generates a true hybrid BLM mesh: graded triangular prism boundary layers near both
 * mold walls (z = 0, z = thickness) seamlessly conforming to a tetrahedral interior core
 * (using global vertex-ID Dompierre 3-tet prism splitting for exact face conformance).
 */
HybridMesh make_hybrid_blm_prism_tet_mesh(
    Index nx,
    Index ny,
    Index blm_layers_per_wall,
    Index core_layers,
    Real lx,
    Real ly,
    Real thickness,
    Real growth_ratio = 1.25);

}  // namespace openmold::mesh
