# GCC/libstdc++ support varies by target. Check the operations we actually use
# rather than accepting a compiler which only has the __float128 storage type.
include(CheckCXXSourceCompiles)
function(glc_check_quad)
  set(CMAKE_CXX_STANDARD 23)
  set(CMAKE_REQUIRED_LIBRARIES Eigen3::Eigen)
  check_cxx_source_compiles([=[
    #include <stdfloat>
    #include <charconv>
    #include <cmath>
    #include <complex>
    #include <limits>
    #include <Eigen/Eigenvalues>
    int main() {
      using R = std::float128_t;
      static_assert(std::numeric_limits<R>::digits == 113 && sizeof(R) == 16);
      R x = std::sqrt(R(2));
      char b[100];
      auto end = std::to_chars(b, b+100, x).ptr;
      std::from_chars(b, end, x);
      using M = Eigen::Matrix<std::complex<R>, Eigen::Dynamic, Eigen::Dynamic>;
      M a = M::Identity(2,2) * std::sin(x);
      Eigen::SelfAdjointEigenSolver<M> solve(a);
      return solve.info() != Eigen::Success;
    }
  ]=] GLC_HAS_BINARY128)
  if(NOT GLC_HAS_BINARY128)
    message(FATAL_ERROR "GLC_WITH_QUAD requires C++23 std::float128_t, math, charconv and Eigen support. Use a supported GCC/libstdc++ toolchain or turn GLC_WITH_QUAD off.")
  endif()
endfunction()
glc_check_quad()

# Only the second compilation is renamed. No namespace macro, C++23 flag
# or quad-precision type escapes into the C++20 client or exact backend.
add_library(glc_quad STATIC ${glc_solver_sources} ${glc_json_sources} src/quad_json.cpp)
set_target_properties(glc_quad PROPERTIES CXX_STANDARD 23 POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(glc_quad PRIVATE glc=glc_quad GLC_QUAD=1 GLC_VERSION="${PROJECT_VERSION}")
target_link_libraries(glc_quad PRIVATE glc_dependencies nlohmann_json::nlohmann_json)
target_link_libraries(glc_json PUBLIC glc_quad)
target_compile_definitions(glc_json PUBLIC GLC_WITH_QUAD=1)
