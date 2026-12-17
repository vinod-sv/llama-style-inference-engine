cmake_minimum_required(VERSION 3.16)
project(transformer_inference_engine LANGUAGES CXX)

add_executable(${PROJECT_NAME} main.cpp model.cpp decoder_layer.cpp embedding.cpp rmsnorm.cpp linear.cpp attention.cpp rope.cpp)
target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)
