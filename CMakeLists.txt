cmake_minimum_required(VERSION 3.16)
project(transformer_inference_engine LANGUAGES CXX)

add_library(decoder STATIC demo_model.cpp model.cpp sampler.cpp decoder_layer.cpp embedding.cpp rmsnorm.cpp linear.cpp attention.cpp rope.cpp)
target_compile_features(decoder PUBLIC cxx_std_17)

add_executable(${PROJECT_NAME} main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE decoder)

# Keep allocation instrumentation out of the timed executable.
add_executable(profile_time profile.cpp)
add_executable(profile_memory profile.cpp)
target_compile_definitions(profile_memory PRIVATE TRACK_MEMORY)
target_link_libraries(profile_time PRIVATE decoder)
target_link_libraries(profile_memory PRIVATE decoder)

include(CTest)
if(BUILD_TESTING)
    add_executable(check_workspace check_workspace.cpp)
    target_link_libraries(check_workspace PRIVATE decoder)
    add_test(NAME workspace COMMAND check_workspace)
endif()
