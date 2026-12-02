# Independently linkable consumer: the only program input is program.ckks.mlir.
set(sdk "${SNABF_MLIR_ROOT}")
set(v "${CMAKE_CURRENT_SOURCE_DIR}")
set(g "${CMAKE_CURRENT_BINARY_DIR}/inc")
enable_language(C)
list(PREPEND CMAKE_MODULE_PATH "${sdk}/lib/cmake/llvm" "${sdk}/lib/cmake/mlir")
include(EmbeddedSDK.cmake)
include(AddLLVM)
include(TableGen)
set(LLVM_OPTIONAL_SOURCES ServerBackend.cpp ArtifactContract.cpp ArtifactPolicy.cpp)
set(LLVM_REQUIRES_EH ON)
set(LLVM_REQUIRES_RTTI ON)
add_tablegen(heir-tblgen HEIR tools/heir-tblgen/TablegenMain.cpp tools/heir-tblgen/CompilationTargetEmitter.cpp)
target_compile_features(heir-tblgen PRIVATE cxx_std_20)
target_include_directories(heir-tblgen SYSTEM PRIVATE "${sdk}/include" "${v}")
if(TARGET MLIRTblGenLib)
  set(mlir_tg MLIRTblGenLib)
else()
  set(mlir_tg MLIRTableGen)
endif()
target_link_libraries(heir-tblgen PRIVATE ${mlir_tg} LLVMTableGen)

function(heir_gen output td flag)
  get_filename_component(dir "${g}/${output}" DIRECTORY)
  get_filename_component(td_dir "${v}/${td}" DIRECTORY)
  add_custom_command(OUTPUT "${g}/${output}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
    COMMAND "${sdk}/bin/mlir-tblgen" "${flag}" "${v}/${td}" -I "${sdk}/include" -I "${v}" -I "${td_dir}"
      -o "${g}/${output}" -d "${g}/${output}.d"
    DEPENDS "${v}/${td}" "${sdk}/bin/mlir-tblgen" DEPFILE "${g}/${output}.d" VERBATIM)
  set(gen_files ${gen_files} "${g}/${output}" PARENT_SCOPE)
endfunction()
function(heir_tablegen output td flag)
  add_custom_command(OUTPUT "${g}/${output}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${g}"
    COMMAND $<TARGET_FILE:heir-tblgen> "${flag}" "${v}/${td}" -I "${v}" -I "${sdk}/include" -o "${g}/${output}" -d "${g}/${output}.d"
    DEPENDS heir-tblgen "${v}/${td}" DEPFILE "${g}/${output}.d" VERBATIM)
  set(gen_files ${gen_files} "${g}/${output}" PARENT_SCOPE)
endfunction()
include(SourceLists.cmake)
heir_tablegen(LattigoCompilationTarget.h.inc lib/Target/Lattigo/TargetConfig.td -gen-compilation-target-struct)
add_custom_target(SNABFHeirGenerated DEPENDS ${gen_files})
add_library(SNABFHeirDialects STATIC ${dialect_src})
add_dependencies(SNABFHeirDialects SNABFHeirGenerated)
target_compile_features(SNABFHeirDialects PUBLIC cxx_std_20)
target_include_directories(SNABFHeirDialects SYSTEM PUBLIC "${v}" "${g}" "${sdk}/include")
target_link_libraries(SNABFHeirDialects PUBLIC MLIRFuncDialect MLIRArithDialect MLIRTensorDialect MLIRMemRefDialect MLIRIR MLIRAffineDialect MLIRSCFDialect)
add_library(SNABFHeirLattigoLowering STATIC ${lower_src})
add_dependencies(SNABFHeirLattigoLowering SNABFHeirGenerated)
target_link_libraries(SNABFHeirLattigoLowering PUBLIC SNABFHeirDialects MLIRTransforms MLIRFuncTransforms MLIRPass)
add_executable(snabf-ckks-codegen ServerBackend.cpp)
add_library(snabf_ckks_artifact STATIC ArtifactContract.cpp ArtifactPolicy.cpp)
target_link_libraries(snabf_ckks_artifact PUBLIC SNABFHeirDialects snabf_parameter_space snabf_encmatvec_noise)
target_link_libraries(snabf-ckks-codegen PRIVATE snabf_ckks_artifact SNABFHeirLattigoLowering MLIRParser)
if(heir_sdk_dso)
  # Keep the project's inline LLVM template instantiations out of the SDK's
  # symbol lookup scope without hiding ASan's interceptors or disabling checks.
  target_link_options(snabf-ckks-codegen PRIVATE "LINKER:--exclude-libs,libSNABFHeirDialects.a:libSNABFHeirLattigoLowering.a")
endif()
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME EmbeddedCKKSSingleFileContract
    COMMAND "${Python3_EXECUTABLE}" -B "${v}/../../../test/compiler/embedded_ckks/test_contract.py" "$<TARGET_FILE:snabf-ckks-codegen>")
endif()
