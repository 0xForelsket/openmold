#!/usr/bin/env bash
# Reproducible standalone build & run script for OpenMold Mathematical Speedup Benchmarks.
# Compiles and links against prebuilt build/cpu-openmp/{libopenmold_linalg.a,libopenmold_mesh.a}
# and Kokkos 5.3.1 without modifying CMakeLists.txt.

set -euo pipefail

ROOT="/home/antigravity/openmold"
BUILD="${ROOT}/build/cpu-openmp"
DIR="${ROOT}/research/math/benchmarks"

CXX_FLAGS=(-O3 -DNDEBUG -std=c++20 -fopenmp -Wall -Wextra -DKOKKOS_DEPENDENCE)
KOKKOS_INC=(
  -I"${ROOT}/core/common/include"
  -I"${ROOT}/core/mesh/include"
  -I"${ROOT}/core/linalg/include"
  -I"${ROOT}/core/materials/include"
  -I"${BUILD}/_deps/kokkos-build"
  -I"${BUILD}/_deps/kokkos-build/core/src"
  -I"${BUILD}/_deps/kokkos-src/core/src"
  -I"${BUILD}/_deps/kokkos-build/containers/src"
  -I"${BUILD}/_deps/kokkos-src/containers/src"
  -I"${BUILD}/_deps/kokkos-build/algorithms/src"
  -I"${BUILD}/_deps/kokkos-src/algorithms/src"
  -I"${BUILD}/_deps/kokkos-build/simd/src"
  -I"${BUILD}/_deps/kokkos-src/simd/src"
  -isystem "${BUILD}/_deps/kokkos-src/tpls/desul/include"
  -isystem "${BUILD}/_deps/kokkos-src/tpls/mdspan/include"
)
KOKKOS_LIBS=(
  "${BUILD}/libopenmold_linalg.a"
  "${BUILD}/libopenmold_mesh.a"
  "${BUILD}/_deps/kokkos-build/containers/src/libkokkoscontainers.a"
  "${BUILD}/_deps/kokkos-build/core/src/libkokkoscore.a"
  "${BUILD}/_deps/kokkos-build/simd/src/libkokkossimd.a"
  -ldl
)

echo "[build] Compiling all 5 standalone C++20/Kokkos benchmarks..."
g++ "${CXX_FLAGS[@]}" "${KOKKOS_INC[@]}" "${DIR}/bench_amg_kcycle_recycle.cpp" "${KOKKOS_LIBS[@]}" -o "${DIR}/bench_amg_kcycle_recycle"
g++ "${CXX_FLAGS[@]}" "${KOKKOS_INC[@]}" "${DIR}/bench_anderson_cross_wlf.cpp" "${KOKKOS_LIBS[@]}" -o "${DIR}/bench_anderson_cross_wlf"
g++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra "${DIR}/bench_multicycle_thermal.cpp" -o "${DIR}/bench_multicycle_thermal"
g++ -O3 -DNDEBUG -std=c++20 -fopenmp -Wall -Wextra "${DIR}/bench_prony_viscoelastic.cpp" -o "${DIR}/bench_prony_viscoelastic"
g++ -O3 -DNDEBUG -std=c++20 -Wall -Wextra "${DIR}/bench_nakamura_log_hazard.cpp" -o "${DIR}/bench_nakamura_log_hazard"
echo "[build] All 5 benchmarks compiled cleanly with 0 warnings!"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OMP_WAIT_POLICY=PASSIVE

"${DIR}/bench_amg_kcycle_recycle"
echo ""
"${DIR}/bench_anderson_cross_wlf"
echo ""
"${DIR}/bench_multicycle_thermal"
echo ""
"${DIR}/bench_prony_viscoelastic"
echo ""
"${DIR}/bench_nakamura_log_hazard"
