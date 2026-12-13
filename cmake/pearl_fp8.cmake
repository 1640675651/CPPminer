# Build V4 as a shared library: its proposal revision and Rust dependencies differ from V3.
set(_fp8_dir "${CMAKE_SOURCE_DIR}/rust/cp-fp8-ffi")
set(_fp8_out "${CMAKE_CURRENT_BINARY_DIR}/fp8-cargo/${_cp_cargo_profile}")
set(_fp8_lib "${_fp8_out}/${CMAKE_SHARED_LIBRARY_PREFIX}cp_fp8_ffi${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(_fp8_outputs "${_fp8_lib}")
if(WIN32)
    if(MSVC)
        set(_fp8_import "${_fp8_out}/cp_fp8_ffi.dll.lib")
    else()
        set(_fp8_import "${_fp8_out}/libcp_fp8_ffi.dll.a")
    endif()
    list(APPEND _fp8_outputs "${_fp8_import}")
endif()
file(GLOB _fp8_sources CONFIGURE_DEPENDS "${_fp8_dir}/src/*.rs")
add_custom_command(
    OUTPUT ${_fp8_outputs}
    COMMAND "${Python3_EXECUTABLE}" "${_fp8_dir}/prepare_upstream.py"
    COMMAND "${CMAKE_COMMAND}" -E env "CARGO_TARGET_DIR=${CMAKE_CURRENT_BINARY_DIR}/fp8-cargo"
            "${CARGO_EXECUTABLE}" ${_cp_cargo_args} --locked --manifest-path "${_fp8_dir}/Cargo.toml"
    WORKING_DIRECTORY "${_fp8_dir}"
    DEPENDS ${_fp8_sources} "${_fp8_dir}/Cargo.lock" "${_fp8_dir}/Cargo.toml"
            "${_fp8_dir}/prepare_upstream.py" "${_fp8_dir}/upstream_adapter.rs"
    COMMENT "Building the pinned Pearl V4 verifier"
    VERBATIM)
add_custom_target(cp_fp8_ffi_build DEPENDS ${_fp8_outputs})
add_library(cp_fp8_ffi SHARED IMPORTED)
set_target_properties(cp_fp8_ffi PROPERTIES IMPORTED_LOCATION "${_fp8_lib}" IMPORTED_NO_SONAME TRUE)
if(WIN32)
    set_target_properties(cp_fp8_ffi PROPERTIES IMPORTED_IMPLIB "${_fp8_import}")
else()
    set_property(TARGET cppminer APPEND PROPERTY BUILD_RPATH "$ORIGIN")
    set_property(TARGET cppminer APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
endif()
add_dependencies(cppminer cp_fp8_ffi_build)
target_link_libraries(cppminer PRIVATE cp_fp8_ffi)
target_sources(cppminer PRIVATE src/common/cp_fp8_mine.cpp)
target_compile_definitions(cppminer PRIVATE CP_ENABLE_PEARL_FP8=1)
add_custom_command(TARGET cppminer POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_fp8_lib}" "$<TARGET_FILE_DIR:cppminer>"
    VERBATIM)
