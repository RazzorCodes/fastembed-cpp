cmake_minimum_required(VERSION 3.20)
project(fastembed_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "" FORCE)

include(FetchContent)

FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG        v0.5
)
FetchContent_MakeAvailable(Corrosion)

corrosion_import_crate(
    MANIFEST_PATH ${CMAKE_CURRENT_SOURCE_DIR}/rust/Cargo.toml
)

# Use the system ORT to avoid downloading at build time
corrosion_set_env_vars(fastembed_rs_ffi
    ORT_STRATEGY=system
    ORT_LIB_LOCATION=/usr/lib64
)

add_library(fastembed_cpp STATIC src/fastembed.cpp)
add_library(fastembed::fastembed ALIAS fastembed_cpp)

target_compile_features(fastembed_cpp PUBLIC cxx_std_23)

target_include_directories(fastembed_cpp
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/rust/include
)

find_package(OpenSSL REQUIRED)

target_link_libraries(fastembed_cpp PUBLIC
    fastembed_rs_ffi
    OpenSSL::SSL
    OpenSSL::Crypto
    /usr/lib64/libonnxruntime.so.1
)
