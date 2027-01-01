cmake_minimum_required(VERSION 3.20)
project(general_linked_cluster VERSION 0.32.9 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(Boost REQUIRED)
find_package(nlohmann_json 3.2 REQUIRED)
set(glc_solver_sources
  src/entropy.cpp src/series.cpp src/model.cpp
  src/clusters.cpp src/high_temperature.cpp src/zero_temperature.cpp src/virtual_hopping.cpp
  src/response.cpp src/excitation.cpp src/rectangles.cpp
  src/bloch.cpp src/pair.cpp src/pair_support.cpp
  src/pair_clusters.cpp src/pair_spectrum.cpp src/pair_series.cpp
  src/sites.cpp src/abstract_sites.cpp src/abstract_pairs.cpp src/pade.cpp src/symmetry.cpp
  src/symmetry_action.cpp src/symmetry_verify.cpp src/symmetry_group.cpp
  src/symmetry_spin_space.cpp src/spin_tensors.cpp src/thermal_response.cpp
  src/isolated_pair.cpp src/particle_grading.cpp src/spin_graph.cpp
  src/local_system.cpp src/internal_symmetry.cpp src/internal_frame.cpp
  src/representations.cpp src/local_symmetry.cpp src/local_axis.cpp
  src/local_clusters.cpp src/local_endpoint.cpp src/local_occupation.cpp src/local_scalar.cpp src/local_waves.cpp src/local_embedding.cpp
  src/local_vacuum.cpp src/band_series.cpp src/static_response.cpp src/inverse_response.cpp
  src/thermal_covariance.cpp src/thermal_cumulants.cpp src/frequency_moments.cpp src/ground_moments.cpp
  src/renyi.cpp src/site_order.cpp src/site_probe.cpp src/pade_analysis.cpp
  src/coupled.cpp
)
set(glc_json_sources
  src/classical.cpp src/classical_symmetry.cpp src/classical_covariance.cpp src/json_api.cpp
  src/local_json.cpp src/symmetry_json.cpp src/thermal_renyi.cpp
)
add_library(glc_dependencies INTERFACE)
target_include_directories(glc_dependencies INTERFACE include)
target_link_libraries(glc_dependencies INTERFACE Eigen3::Eigen Boost::headers)
# Cluster workers own parallelism; avoid nested or implicit Eigen worker pools.
target_compile_definitions(glc_dependencies INTERFACE EIGEN_DONT_PARALLELIZE=1)
# Use the same Eigen alignment and instruction set in every translation unit
# and in C++ consumers. Leave portable distribution builds at the toolchain default.
option(GLC_NATIVE_ARCH "Optimize for the build CPU (local builds only)" OFF)
if(GLC_NATIVE_ARCH)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" GLC_HAS_MARCH_NATIVE)
  if(NOT GLC_HAS_MARCH_NATIVE)
    message(FATAL_ERROR "GLC_NATIVE_ARCH requires compiler support for -march=native")
  endif()
  target_compile_options(glc_dependencies INTERFACE -march=native -ffp-contract=off)
endif()
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(glc_dependencies INTERFACE OpenMP::OpenMP_CXX)
  target_compile_definitions(glc_dependencies INTERFACE GLC_HAVE_OPENMP=1)
endif()
option(GLC_WITH_SPGLIB "Enable optional spglib symmetry inference" ON)
if(GLC_WITH_SPGLIB)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(SPGLIB QUIET IMPORTED_TARGET spglib)
    if(SPGLIB_FOUND)
      target_link_libraries(glc_dependencies INTERFACE PkgConfig::SPGLIB)
      target_compile_definitions(glc_dependencies INTERFACE GLC_HAVE_SPGLIB=1)
    endif()
  endif()
endif()
add_library(glc_core ${glc_solver_sources})
target_sources(glc_core PRIVATE
  src/abstract_thermal.cpp src/thermal_products.cpp src/strong_coupling.cpp src/strong_paths.cpp
  src/strong_zeeman.cpp
  src/nlce.cpp src/nlce_cuda.cpp src/nlce_basis.cpp src/nlce_charge.cpp src/nlce_ed.cpp
  src/nlce_sums.cpp src/nlce_sectors.cpp src/nlce_xdiag.cpp
  src/nlce_entropy.cpp src/nlce_negativity.cpp src/nlce_evolve.cpp src/nlce_krylov.cpp
)
option(GLC_WITH_XDIAG "Enable XDiag iteration for ground-state NLCE" OFF)
if(GLC_WITH_XDIAG)
  find_package(xdiag 0.6 CONFIG REQUIRED)
  target_link_libraries(glc_core PRIVATE xdiag::xdiag)
  set_property(SOURCE src/nlce_xdiag.cpp APPEND PROPERTY COMPILE_DEFINITIONS GLC_HAVE_XDIAG=1)
endif()
option(GLC_WITH_CUDA "Enable optional CUDA thermal NLCE dense solves and products" OFF)
if(GLC_WITH_CUDA)
  if(NOT UNIX)
    message(FATAL_ERROR "The optional CUDA backend requires dlopen")
  endif()
  find_package(CUDAToolkit 12 REQUIRED)
  # Resolve only the toolkit ABI used by these headers. A wheel can still
  # load and run CPU jobs on machines without any NVIDIA libraries.
  foreach(lib cudart cublas cusolver)
    get_target_property(path CUDA::${lib} IMPORTED_LOCATION)
    get_filename_component(real "${path}" REALPATH)
    string(REGEX MATCH "lib${lib}[.]so[.][0-9]+" soname "${real}")
    if(NOT soname)
      message(FATAL_ERROR "Cannot determine CUDA library ABI from ${real}")
    endif()
    set_property(SOURCE src/nlce_cuda.cpp APPEND PROPERTY COMPILE_DEFINITIONS
                 "GLC_${lib}=\"${soname}\"")
  endforeach()
  set_property(SOURCE src/nlce_cuda.cpp APPEND PROPERTY COMPILE_DEFINITIONS GLC_HAVE_CUDA=1)
  set_property(SOURCE src/nlce_cuda.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CUDAToolkit_INCLUDE_DIRS}")
  target_link_libraries(glc_core PRIVATE ${CMAKE_DL_LIBS})
endif()
option(GLC_WITH_MKL "Enable sequential oneMKL dense thermal eigensolvers" OFF)
if(GLC_WITH_MKL)
  # Keep the cluster scheduler in charge of the entire thread budget.
  # Do not redirect Eigen or other LAPACK users to this implementation.
  set(MKL_THREADING sequential)
  set(MKL_INTERFACE lp64)
  set(MKL_LINK dynamic)
  find_package(MKL CONFIG REQUIRED)
  if(NOT MKL_THREADING STREQUAL "sequential" OR NOT MKL_LINK STREQUAL "dynamic")
    message(FATAL_ERROR "GLC needs the sequential oneMKL component libraries")
  endif()
  set_property(SOURCE src/nlce_ed.cpp APPEND PROPERTY COMPILE_DEFINITIONS GLC_HAVE_MKL=1)
  set_property(SOURCE src/nlce_ed.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${MKL_INCLUDE}")
  add_library(glc_mkl INTERFACE)
  target_link_libraries(glc_mkl INTERFACE "$<LINK_ONLY:MKL::MKL>")
  target_link_libraries(glc_core PRIVATE glc_mkl)
endif()
target_link_libraries(glc_core PUBLIC glc_dependencies)
target_compile_options(glc_core PRIVATE -Wall -Wextra -Wpedantic)
add_library(glc_json ${glc_json_sources} src/nlce_json.cpp src/abstract_json.cpp)
target_link_libraries(glc_json PUBLIC glc_core nlohmann_json::nlohmann_json)
target_compile_definitions(glc_json PRIVATE GLC_VERSION="${PROJECT_VERSION}")
option(GLC_WITH_QUAD "Build the optional IEEE binary128 solver" OFF)
if(GLC_WITH_QUAD)
  include(cmake/Quad.cmake)
endif()
option(GLC_WITH_EXACT "Enable GMP rational linked-cluster calculations" OFF)
if(GLC_WITH_EXACT)
  find_path(GLC_GMPXX_INCLUDE gmpxx.h REQUIRED)
  find_library(GLC_GMPXX_LIBRARY gmpxx REQUIRED)
  find_library(GLC_GMP_LIBRARY gmp REQUIRED)
  target_sources(glc_core PRIVATE src/exact_driver.cpp src/exact_static.cpp src/exact_bloch.cpp src/exact_thermal.cpp)
  target_sources(glc_json PRIVATE src/exact_json.cpp)
  foreach(target glc_core glc_json)
    target_include_directories(${target} PRIVATE ${GLC_GMPXX_INCLUDE})
    target_link_libraries(${target} PRIVATE ${GLC_GMPXX_LIBRARY} ${GLC_GMP_LIBRARY})
    target_compile_definitions(${target} PRIVATE GLC_WITH_EXACT=1)
  endforeach()
endif()
add_executable(glc src/main.cpp)
target_link_libraries(glc PRIVATE glc_json)
option(GLC_BUILD_PYTHON "Build the native Python interface" OFF)
if(GLC_BUILD_PYTHON)
  find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  include(vendor/crystal-geometry/cmake/use.cmake)
  set_target_properties(glc_core glc_json PROPERTIES POSITION_INDEPENDENT_CODE ON)
  pybind11_add_module(_native NO_EXTRAS python/bindings.cpp python/pade_bindings.cpp)
  target_link_libraries(_native PRIVATE glc_json crystal_geometry::core)
  target_compile_definitions(_native PRIVATE GLC_VERSION="${PROJECT_VERSION}")
  set_target_properties(_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/glc")
  # Track file contents as well as additions so an incremental native build
  # never pairs a new extension with stale wrappers or example inputs.
  file(GLOB GLC_PYTHON_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/glc/*.py")
  foreach(source IN LISTS GLC_PYTHON_SOURCES)
    get_filename_component(name "${source}" NAME)
    configure_file("${source}" "${CMAKE_BINARY_DIR}/python/glc/${name}" COPYONLY)
  endforeach()
  file(GLOB GLC_EXAMPLE_INPUTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/examples/native/*.json")
  foreach(source IN LISTS GLC_EXAMPLE_INPUTS)
    get_filename_component(name "${source}" NAME)
    configure_file("${source}" "${CMAKE_BINARY_DIR}/python/glc/examples/${name}" COPYONLY)
  endforeach()
  install(TARGETS _native LIBRARY DESTINATION glc)
  install(FILES ${GLC_EXAMPLE_INPUTS} DESTINATION glc/examples)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(glc_eigenpair_tests tests/test_nlce_eigenpairs.cpp)
  target_include_directories(glc_eigenpair_tests PRIVATE src)
  add_test(NAME nlce_eigenpairs COMMAND glc_eigenpair_tests)
  if(GLC_WITH_CUDA)
    add_executable(glc_cuda_tests tests/test_nlce_cuda.cpp)
    target_link_libraries(glc_cuda_tests PRIVATE glc_core)
    target_include_directories(glc_cuda_tests PRIVATE src)
    add_test(NAME cuda_dense COMMAND glc_cuda_tests)
    set_tests_properties(cuda_dense PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(glc_interval_tests tests/test_strong_intervals.cpp)
  target_link_libraries(glc_interval_tests PRIVATE glc_core)
  target_include_directories(glc_interval_tests PRIVATE src)
  add_test(NAME imaginary_time_intervals COMMAND glc_interval_tests)
  add_executable(glc_local_tests tests/test_local_system.cpp)
  target_link_libraries(glc_local_tests PRIVATE glc_core)
  add_test(NAME local_algebra COMMAND glc_local_tests)
  add_executable(glc_local_clusters_tests tests/test_local_clusters.cpp)
  target_link_libraries(glc_local_clusters_tests PRIVATE glc_core)
  add_test(NAME local_clusters COMMAND glc_local_clusters_tests)
  add_executable(glc_abstract_tests tests/test_abstract_graph.cpp)
  target_link_libraries(glc_abstract_tests PRIVATE glc_core)
  target_include_directories(glc_abstract_tests PRIVATE src)
  add_test(NAME abstract_graphs COMMAND glc_abstract_tests)
  add_executable(glc_internal_tests tests/test_internal_symmetry.cpp)
  target_link_libraries(glc_internal_tests PRIVATE glc_core)
  target_include_directories(glc_internal_tests PRIVATE src)
  add_test(NAME local_internal_symmetry COMMAND glc_internal_tests)
  add_executable(glc_vacuum_tests tests/test_local_vacuum.cpp)
  target_link_libraries(glc_vacuum_tests PRIVATE glc_core)
  target_include_directories(glc_vacuum_tests PRIVATE src)
  add_test(NAME local_vacuum COMMAND glc_vacuum_tests)
  add_executable(glc_classical_block_tests tests/test_classical_blocks.cpp)
  target_link_libraries(glc_classical_block_tests PRIVATE glc_core nlohmann_json::nlohmann_json)
  target_include_directories(glc_classical_block_tests PRIVATE src)
  add_test(NAME classical_block_catalogue COMMAND glc_classical_block_tests)
  add_executable(glc_resource_tests tests/test_resource_limits.cpp)
  target_link_libraries(glc_resource_tests PRIVATE glc_core)
  target_include_directories(glc_resource_tests PRIVATE src)
  add_test(NAME native_resource_limits COMMAND glc_resource_tests)
  option(GLC_BLOCH_REFERENCE "Assemble restricted Bloch matrices for numerical comparisons" OFF)
  if(GLC_BLOCH_REFERENCE)
    set_property(SOURCE src/bloch.cpp tests/test_bloch.cpp APPEND PROPERTY COMPILE_DEFINITIONS GLC_BLOCH_REFERENCE=1)
  endif()
  add_executable(glc_bloch_tests tests/test_bloch.cpp)
  target_link_libraries(glc_bloch_tests PRIVATE glc_core)
  target_include_directories(glc_bloch_tests PRIVATE src)
  add_test(NAME bloch_transitions COMMAND glc_bloch_tests)
  add_executable(glc_tests tests/test_core.cpp)
  target_link_libraries(glc_tests PRIVATE glc_core)
  target_include_directories(glc_tests PRIVATE src)
  add_test(NAME core_and_physics COMMAND glc_tests)
  add_executable(glc_pair_tests tests/test_pairs.cpp)
  target_link_libraries(glc_pair_tests PRIVATE glc_core)
  target_include_directories(glc_pair_tests PRIVATE src)
  add_test(NAME two_particle COMMAND glc_pair_tests)
  add_executable(glc_pair_support_tests tests/test_pair_support.cpp)
  target_link_libraries(glc_pair_support_tests PRIVATE glc_core)
  target_include_directories(glc_pair_support_tests PRIVATE src)
  add_test(NAME pair_support COMMAND glc_pair_support_tests)
  add_executable(glc_coupled_tests tests/test_coupled.cpp)
  target_link_libraries(glc_coupled_tests PRIVATE glc_core)
  target_include_directories(glc_coupled_tests PRIVATE src)
  add_test(NAME coupled_spectators COMMAND glc_coupled_tests)
  add_executable(glc_symmetry_tests tests/test_symmetry.cpp)
  target_link_libraries(glc_symmetry_tests PRIVATE glc_core)
  add_test(NAME symmetry_algebra COMMAND glc_symmetry_tests)
  if(SPGLIB_FOUND AND GLC_WITH_SPGLIB)
    add_test(NAME cli_symmetry_report COMMAND glc symmetry ${CMAKE_CURRENT_SOURCE_DIR}/examples/native/neel_square.json)
    add_test(NAME cli_neel_fourth_order COMMAND glc run ${CMAKE_CURRENT_SOURCE_DIR}/examples/native/neel_square.json --order 4)
  endif()
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(GLC_BUILD_PYTHON AND Python3_Interpreter_FOUND)
    # External reference only on request. Default builds and CTest need no Julia.
    function(add_lincege_check target)
      add_custom_target(${target}
        COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${CMAKE_BINARY_DIR}/python"
          "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
          ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/lincege/check.py ${ARGN}
        DEPENDS _native USES_TERMINAL VERBATIM)
    endfunction()
    add_lincege_check(check_lincege)
    add_lincege_check(check_lincege_extended --extended)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import pytest"
      RESULT_VARIABLE GLC_PYTEST_AVAILABLE OUTPUT_QUIET ERROR_QUIET)
    if(GLC_PYTEST_AVAILABLE EQUAL 0)
      add_test(NAME python_interface COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_quad.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pade_analysis.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sequence.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_particle_grading.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_isolated_pair.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_exact_python.py ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_local_python.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_local_endpoints.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_inverse_response.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strong_coupling.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_internal_symmetry.py ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_representations.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_calculations.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cylinder.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reference_fields.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_auxiliary_field.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_coupled.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pair_green.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ground_moments.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_renyi.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abstract_thermal.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abstract_ground.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ising_reference.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abstract_inputs.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abstract_moments.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_automatic_selection.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_backend_matrix.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_cumulants.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_renyi.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_virtual_hopping.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_onsite_support.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mixed_ising.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_equal_time.py)
      set_tests_properties(python_interface PROPERTIES TIMEOUT 600)
      add_test(NAME resource_limits COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_resource_limits.py)
      add_test(NAME spin_observable COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spin_observable.py)
      add_test(NAME classical_thermal COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classical.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classical_covariance.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classical_symmetry.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classical_contour.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classical_renormalized.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_classical_vector_blocks.py)
      add_test(NAME spin_api COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spin_api.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spin_interchange.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spin_polynomial.py)
      # The optional verifier is a separate NumPy package in development checkouts.
      set(glc_nlce_paths "${CMAKE_BINARY_DIR}/python")
      if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/glc-ed/glc_ed/__init__.py")
        list(APPEND glc_nlce_paths "${CMAKE_CURRENT_SOURCE_DIR}/glc-ed")
      endif()
      cmake_path(CONVERT "${glc_nlce_paths}" TO_NATIVE_PATH_LIST glc_nlce_pythonpath)
      add_test(NAME numerical_linked_clusters COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${glc_nlce_pythonpath}" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_measurements.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_charge.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_sectors.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_cuda.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_xdiag.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_states.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_negativity.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_sums.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_sums_ed.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_time.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_nlce_ed.py)
      add_test(NAME thermal_response COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_response.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_covariance.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_moments.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_qfi.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_selection.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_precision.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_thermal_bridges.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_field_derivatives.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frequency_moments.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_measurements.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_enumeration.py)
      add_test(NAME symmetry_integration COMMAND ${CMAKE_COMMAND} -E env
        "PYTHONPATH=${CMAKE_BINARY_DIR}/python" "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
        "GLC_TEST_BINARY=$<TARGET_FILE:glc>"
        ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_symmetry_python.py)
    else()
      message(STATUS "pytest not installed for ${Python3_EXECUTABLE}; Python interface test disabled")
    endif()
  endif()
  if(Python3_Interpreter_FOUND)
    add_test(NAME spin_graph_equivalence COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_spin_graphs.py --binary $<TARGET_FILE:glc>
      --threads $<IF:$<BOOL:${OpenMP_CXX_FOUND}>,4,1>)
    set_tests_properties(spin_graph_equivalence PROPERTIES LABELS "quantum")
    add_test(NAME arithmetic_contract COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_exact.py $<TARGET_FILE:glc>
      $<IF:$<BOOL:${GLC_WITH_EXACT}>,ON,OFF> $<IF:$<BOOL:${OpenMP_CXX_FOUND}>,4,1>)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
      RESULT_VARIABLE GLC_NUMPY_AVAILABLE OUTPUT_QUIET ERROR_QUIET)
    if(GLC_NUMPY_AVAILABLE EQUAL 0)
      add_test(NAME thermal_half_powers COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_thermal_half_powers.py --binary $<TARGET_FILE:glc>)
      set_tests_properties(thermal_half_powers PROPERTIES LABELS "quantum" TIMEOUT 300)
    endif()
    set(reference_test_options)
    if(NOT (GLC_WITH_SPGLIB AND SPGLIB_FOUND))
      list(APPEND reference_test_options --no-symmetry)
    endif()
    if(NOT OpenMP_CXX_FOUND)
      list(APPEND reference_test_options --serial)
    endif()
    add_test(NAME reference_observable_identity COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_reference_observable.py --binary $<TARGET_FILE:glc>
      ${reference_test_options})
    set_tests_properties(reference_observable_identity PROPERTIES LABELS "quantum" TIMEOUT 180)
    add_test(NAME rectangle_order_cone COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_rectangle_order_cone.py --binary $<TARGET_FILE:glc>)
    set_tests_properties(rectangle_order_cone PROPERTIES LABELS "quantum" TIMEOUT 180)
    add_test(NAME rectangle_compact_states COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_rectangle_compact.py --binary $<TARGET_FILE:glc>)
    set_tests_properties(rectangle_compact_states PROPERTIES LABELS "quantum" TIMEOUT 120)
    add_test(NAME site_compact_states COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_site_compact.py --binary $<TARGET_FILE:glc>)
    set_tests_properties(site_compact_states PROPERTIES LABELS "quantum" TIMEOUT 120)
    add_test(NAME multilevel_cli COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_multilevel.py --binary $<TARGET_FILE:glc>)
  endif()
  add_test(NAME cli_high_temperature COMMAND glc run ${CMAKE_CURRENT_SOURCE_DIR}/examples/native/heisenberg_square.json --no-symmetry)
  add_test(NAME cli_anisotropic COMMAND glc run ${CMAKE_CURRENT_SOURCE_DIR}/examples/native/anisotropic_chain.json)
  add_test(NAME cli_pade COMMAND glc pade ${CMAKE_CURRENT_SOURCE_DIR}/tests/geometric.json 0 1 --at 0.25)
  add_test(NAME cli_pade_table COMMAND glc pade-table ${CMAKE_CURRENT_SOURCE_DIR}/tests/geometric.json --at 0.25)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Verification.cmake" OPTIONAL)
