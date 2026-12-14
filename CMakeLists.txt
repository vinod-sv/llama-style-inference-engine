cmake_minimum_required(VERSION 3.16)
project(transformer_inference_engine LANGUAGES CXX)

add_executable(embedding_demo demo.cpp model.cpp embedding.cpp rmsnorm.cpp linear.cpp attention.cpp rope.cpp)
target_compile_features(embedding_demo PRIVATE cxx_std_17)
