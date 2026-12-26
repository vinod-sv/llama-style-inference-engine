cmake_minimum_required(VERSION 3.16)
project(transformer_inference_engine LANGUAGES CXX)

find_package(nlohmann_json 3.11 QUIET)
add_library(decoder STATIC
    examples/demo_model.cpp
    src/model/model.cpp
    src/model/model_config.cpp
    src/model/decoder_layer.cpp
    src/loaders/model_loader.cpp
    src/loaders/float_weights.cpp
    src/loaders/gguf/checkpoint.cpp
    src/loaders/gguf/gguf.cpp
    src/loaders/gguf/quantized.cpp
    src/loaders/safetensors/checkpoint.cpp
    src/loaders/safetensors/safetensors.cpp
    src/inference/sampler.cpp
    src/inference/conversation.cpp
    src/ops/embedding.cpp
    src/ops/rmsnorm.cpp
    src/ops/linear.cpp
    src/ops/attention.cpp
    src/ops/rope.cpp
    src/tokenizer/tokenizer.cpp
    src/tokenizer/tokenizer_unicode.cpp
    src/tokenizer/chat_template.cpp)
target_include_directories(decoder PUBLIC src examples)
if(WIN32)
    target_link_libraries(decoder PRIVATE icu)
else()
    find_package(ICU REQUIRED COMPONENTS uc)
    target_link_libraries(decoder PRIVATE ICU::uc)
endif()
add_library(json_headers INTERFACE)
if(nlohmann_json_FOUND)
    target_link_libraries(json_headers INTERFACE nlohmann_json::nlohmann_json)
else()
    file(DOWNLOAD https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp
        "${CMAKE_CURRENT_BINARY_DIR}/include/nlohmann/json.hpp"
        EXPECTED_HASH SHA256=aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63
        TLS_VERIFY ON)
    target_include_directories(json_headers INTERFACE "${CMAKE_CURRENT_BINARY_DIR}/include")
endif()
target_link_libraries(decoder PRIVATE json_headers)
target_compile_features(decoder PUBLIC cxx_std_17)

add_executable(${PROJECT_NAME} src/main.cpp)
if(MSVC)
    # Preserve Unicode prompts in narrow argv on Windows.
    target_sources(${PROJECT_NAME} PRIVATE src/utf8.manifest)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE decoder)

option(BUILD_SERVER "Build the loopback HTTP inference server" ON)
if(BUILD_SERVER)
    find_package(Threads REQUIRED)
    file(DOWNLOAD https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.72.0/httplib.h
        "${CMAKE_CURRENT_BINARY_DIR}/include/httplib.h"
        EXPECTED_HASH SHA256=f80415b523826eba32ce12cbcea998e90b0af70074216335baa1b61c677e5ed6
        TLS_VERIFY ON)
    add_executable(transformer_inference_server src/server/main.cpp src/server/completion.cpp)
    target_include_directories(transformer_inference_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include")
    target_link_libraries(transformer_inference_server PRIVATE decoder json_headers Threads::Threads)
    if(WIN32)
        target_link_libraries(transformer_inference_server PRIVATE ws2_32)
    endif()
    if(MSVC)
        target_sources(transformer_inference_server PRIVATE src/utf8.manifest)
        target_compile_options(transformer_inference_server PRIVATE /bigobj)
    endif()
endif()

# Keep allocation instrumentation out of the timed executable.
add_executable(profile_time benchmarks/profile.cpp)
add_executable(profile_memory benchmarks/profile.cpp)
target_compile_definitions(profile_memory PRIVATE TRACK_MEMORY)
target_link_libraries(profile_time PRIVATE decoder)
target_link_libraries(profile_memory PRIVATE decoder)

include(CTest)
if(BUILD_TESTING)
    add_executable(check_gguf tests/check_gguf.cpp)
    target_link_libraries(check_gguf PRIVATE decoder)
    add_test(NAME gguf COMMAND check_gguf)

    add_executable(check_config tests/check_config.cpp)
    target_link_libraries(check_config PRIVATE decoder)
    add_test(NAME config COMMAND check_config
        "${CMAKE_CURRENT_SOURCE_DIR}/../checkpoints/SmolLM2-135M-Instruct/config.json")

    add_executable(check_heads tests/check_heads.cpp)
    target_link_libraries(check_heads PRIVATE decoder)
    add_test(NAME heads COMMAND check_heads)

    add_executable(check_workspace tests/check_workspace.cpp)
    target_link_libraries(check_workspace PRIVATE decoder)
    add_test(NAME workspace COMMAND check_workspace)

    add_executable(check_generation tests/check_generation.cpp)
    target_link_libraries(check_generation PRIVATE decoder)
    add_test(NAME generation COMMAND check_generation)

    add_executable(check_loader tests/check_loader.cpp)
    target_link_libraries(check_loader PRIVATE decoder)
    add_test(NAME loader COMMAND check_loader)

    # Run manually from the repository root with the local checkpoint assets.
    add_executable(check_conversation tests/check_conversation.cpp)
    target_link_libraries(check_conversation PRIVATE decoder)
endif()
