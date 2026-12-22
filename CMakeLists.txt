cmake_minimum_required(VERSION 3.28)
project(OpenMold VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(OPENMOLD_ENABLE_MPI "Enable MPI distributed multi-GPU/CPU parallelism" OFF)
option(OPENMOLD_ENABLE_USD_BREP "Enable optional NVIDIA Omniverse usd-brep NURBS kernel" OFF)
option(OPENMOLD_ENABLE_PYTHON "Build nanobind Python SDK" ON)
option(OPENMOLD_BUILD_TESTS "Build Catch2 Phase 0 V&V test suite" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchContent)

# --- Kokkos (Apache-2.0 with LLVM Exception) ---
set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(Kokkos_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  Kokkos
  GIT_REPOSITORY https://github.com/kokkos/kokkos.git
  GIT_TAG 5.3.1
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(Kokkos)

# --- Optional MPI ---
if(OPENMOLD_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
endif()

# --- Common Header-Only Interface Library ---
add_library(openmold_common INTERFACE)
target_include_directories(openmold_common INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/core/common/include
)
target_link_libraries(openmold_common INTERFACE Kokkos::kokkos)
if(OPENMOLD_ENABLE_MPI)
  target_compile_definitions(openmold_common INTERFACE OPENMOLD_HAS_MPI=1)
  target_link_libraries(openmold_common INTERFACE MPI::MPI_CXX)
endif()

# --- Core Libraries ---
add_library(openmold_mesh STATIC
  core/mesh/src/mesh.cpp
  core/mesh/src/blm_generators.cpp
)
target_include_directories(openmold_mesh PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/mesh/include
)
target_link_libraries(openmold_mesh PUBLIC openmold_common)

add_library(openmold_linalg STATIC
  core/linalg/src/amg.cpp
  core/linalg/src/block_amg.cpp
  core/linalg/src/schur_precond.cpp
)
target_include_directories(openmold_linalg PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/linalg/include
)
target_link_libraries(openmold_linalg PUBLIC openmold_common openmold_mesh)

add_library(openmold_io STATIC
  core/io/src/vtk_xdmf_writer.cpp
)
target_include_directories(openmold_io PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/io/include
)
target_link_libraries(openmold_io PUBLIC openmold_mesh)

add_library(openmold_materials STATIC
  core/materials/src/opms.cpp
)
target_include_directories(openmold_materials PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/materials/include
)
target_link_libraries(openmold_materials PUBLIC openmold_common)

add_library(openmold_process STATIC
  core/process/src/controller.cpp
)
target_include_directories(openmold_process PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/process/include
)
target_link_libraries(openmold_process PUBLIC openmold_common)

add_library(openmold_fvm STATIC
  core/fvm/src/fill_pack_solver.cpp
  core/fvm/src/moldflow_physics.cpp
)
target_include_directories(openmold_fvm PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/fvm/include
)
target_link_libraries(openmold_fvm PUBLIC
  openmold_common
  openmold_mesh
  openmold_linalg
  openmold_materials
  openmold_process
)

add_library(openmold_cad STATIC
  cad/src/surface_mesh.cpp
  cad/src/usd_brep_adapter.cpp
)
target_include_directories(openmold_cad PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/cad/include
)
target_link_libraries(openmold_cad PUBLIC openmold_common)
if(OPENMOLD_ENABLE_USD_BREP)
  find_package(UsdBRep REQUIRED)
  target_link_libraries(openmold_cad PUBLIC UsdBRep::UsdBRep)
endif()

add_library(openmold_mesher STATIC
  mesher/src/blm_mesher.cpp
  mesher/src/external_importers.cpp
)
target_include_directories(openmold_mesher PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/mesher/include
)
target_link_libraries(openmold_mesher PUBLIC
  openmold_common
  openmold_mesh
  openmold_io
  openmold_cad
)

add_library(openmold_runners STATIC
  core/runners/src/runner_solver.cpp
)
target_include_directories(openmold_runners PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/runners/include
)
target_link_libraries(openmold_runners PUBLIC
  openmold_common
  openmold_mesh
  openmold_materials
)

add_library(openmold_cooling STATIC
  core/cooling/src/pipe_network.cpp
  core/cooling/src/cht_solver.cpp
  core/cooling/src/bem_solver.cpp
  core/cooling/src/multi_cycle.cpp
)
target_include_directories(openmold_cooling PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/cooling/include
)
target_link_libraries(openmold_cooling PUBLIC
  openmold_common
  openmold_mesh
  openmold_linalg
)

add_library(openmold_fibers STATIC
  core/fibers/src/orientation_solver.cpp
  core/fibers/src/micromechanics.cpp
)
target_include_directories(openmold_fibers PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/fibers/include
)
target_link_libraries(openmold_fibers PUBLIC
  openmold_common
  openmold_mesh
)

add_library(openmold_fem STATIC
  core/fem/src/elements.cpp
  core/fem/src/viscoelastic.cpp
  core/fem/src/warpage_solver.cpp
  core/fem/src/crims.cpp
)
target_include_directories(openmold_fem PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/fem/include
)
target_link_libraries(openmold_fem PUBLIC
  openmold_common
  openmold_mesh
  openmold_linalg
)

add_library(openmold_specialty STATIC
  core/specialty/src/kinetics.cpp
  core/specialty/src/multishot.cpp
  core/specialty/src/gas_assist.cpp
)
target_include_directories(openmold_specialty PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/specialty/include
)
target_link_libraries(openmold_specialty PUBLIC
  openmold_common
  openmold_mesh
  openmold_linalg
  openmold_materials
)

add_library(openmold_pipeline STATIC
  core/pipeline/src/mold_pipeline.cpp
)
target_include_directories(openmold_pipeline PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core/pipeline/include
)
target_link_libraries(openmold_pipeline PUBLIC
  openmold_common
  openmold_mesh
  openmold_linalg
  openmold_io
  openmold_materials
  openmold_process
  openmold_fvm
  openmold_runners
  openmold_cooling
  openmold_fibers
  openmold_fem
  openmold_specialty
)

# --- Python SDK (nanobind, BSD-3-Clause) ---
if(OPENMOLD_ENABLE_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  FetchContent_Declare(
    nanobind
    GIT_REPOSITORY https://github.com/wjakob/nanobind.git
    GIT_TAG v2.9.2
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(nanobind)

  nanobind_add_module(_openmold_core
    python/bindings.cpp
  )
  target_link_libraries(_openmold_core PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_io
    openmold_materials
    openmold_process
    openmold_fvm
    openmold_cad
    openmold_mesher
    openmold_runners
    openmold_cooling
    openmold_fibers
    openmold_fem
    openmold_specialty
    openmold_pipeline
  )
  set_target_properties(_openmold_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/openmold"
  )
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/python/openmold/__init__.py
    ${CMAKE_BINARY_DIR}/python/openmold/__init__.py
    COPYONLY
  )
  configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/python/openmold/cli.py
    ${CMAKE_BINARY_DIR}/python/openmold/cli.py
    COPYONLY
  )
  foreach(_mat_py __init__.py opms_validator.py curve_fitter.py udb_importer.py)
    configure_file(
      ${CMAKE_CURRENT_SOURCE_DIR}/python/openmold/materials/${_mat_py}
      ${CMAKE_BINARY_DIR}/python/openmold/materials/${_mat_py}
      COPYONLY
    )
  endforeach()
  foreach(_opt_py __init__.py gate_advisor.py runner_balancer.py doe_bayesian.py warpage_compensation.py)
    configure_file(
      ${CMAKE_CURRENT_SOURCE_DIR}/python/openmold/opt/${_opt_py}
      ${CMAKE_BINARY_DIR}/python/openmold/opt/${_opt_py}
      COPYONLY
    )
  endforeach()
endif()

# --- Verification & Validation Tests (Catch2, BSL-1.0) ---
if(OPENMOLD_BUILD_TESTS)
  enable_testing()
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.9.1
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(Catch2)
  list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  include(Catch)

  add_executable(openmold_phase0_tests
    vv/phase0/test_main.cpp
    vv/phase0/test_mesh.cpp
    vv/phase0/test_linalg_amg.cpp
    vv/phase0/test_fvm_poisson_vv.cpp
  )
  target_link_libraries(openmold_phase0_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_io
    Catch2::Catch2
  )
  catch_discover_tests(openmold_phase0_tests)

  add_executable(openmold_phase1_tests
    vv/phase1/test_main.cpp
    vv/phase1/test_materials.cpp
    vv/phase1/test_process.cpp
    vv/phase1/test_fvm_fill_pack.cpp
  )
  target_compile_definitions(openmold_phase1_tests PRIVATE
    OPENMOLD_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(openmold_phase1_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_io
    openmold_materials
    openmold_process
    openmold_fvm
    Catch2::Catch2
  )
  catch_discover_tests(openmold_phase1_tests)

  add_executable(openmold_phase2_tests
    vv/phase2/test_main.cpp
    vv/phase2/test_cad_blm_mesher.cpp
    vv/phase2/test_runners.cpp
  )
  target_link_libraries(openmold_phase2_tests PRIVATE
    openmold_mesh
    openmold_io
    openmold_materials
    openmold_cad
    openmold_mesher
    openmold_runners
    Catch2::Catch2
  )
  catch_discover_tests(openmold_phase2_tests)

  add_executable(openmold_phase3_tests
    vv/phase3/test_main.cpp
    vv/phase3/test_cooling.cpp
  )
  target_link_libraries(openmold_phase3_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_cooling
    Catch2::Catch2
  )
  catch_discover_tests(openmold_phase3_tests)

  add_executable(openmold_phase4_tests
    vv/phase4/test_main.cpp
    vv/phase4/test_fibers.cpp
    vv/phase4/test_warpage.cpp
  )
  target_link_libraries(openmold_phase4_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_fibers
    openmold_fem
    Catch2::Catch2
  )
  catch_discover_tests(openmold_phase4_tests)

  add_executable(openmold_phase5_tests
    vv/phase5/test_main.cpp
    vv/phase5/test_specialty.cpp
  )
  target_link_libraries(openmold_phase5_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_materials
    openmold_specialty
    Catch2::Catch2
  )
  catch_discover_tests(openmold_phase5_tests)

  add_executable(openmold_parity_linalg_tests
    vv/parity/test_main.cpp
    vv/parity/test_gpu_linalg_parity.cpp
  )
  target_link_libraries(openmold_parity_linalg_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_fem
    Catch2::Catch2
  )
  catch_discover_tests(openmold_parity_linalg_tests)

  add_executable(openmold_parity_physics_tests
    vv/parity/test_main.cpp
    vv/parity/test_fvm_moldflow_physics.cpp
    vv/parity/test_fem_parity.cpp
  )
  target_link_libraries(openmold_parity_physics_tests PRIVATE
    openmold_mesh
    openmold_linalg
    openmold_materials
    openmold_process
    openmold_fvm
    openmold_fem
    Catch2::Catch2
  )
  catch_discover_tests(openmold_parity_physics_tests)

  add_executable(openmold_parity_cad_tests
    vv/parity/test_main.cpp
    vv/parity/test_ugly_cad_blm.cpp
  )
  target_link_libraries(openmold_parity_cad_tests PRIVATE
    openmold_mesh
    openmold_io
    openmold_cad
    openmold_mesher
    Catch2::Catch2
  )
  catch_discover_tests(openmold_parity_cad_tests)

  add_executable(openmold_tier3_tests
    vv/tier3/test_main.cpp
    vv/tier3/test_tier3_benchmarks.cpp
  )
  target_compile_definitions(openmold_tier3_tests PRIVATE
    OPENMOLD_EXTERNAL_TEST_MAIN
  )
  target_link_libraries(openmold_tier3_tests PRIVATE
    openmold_pipeline
    Catch2::Catch2
  )
  catch_discover_tests(openmold_tier3_tests)
endif()
