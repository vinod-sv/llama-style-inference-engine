#include "linear.h"

#include <stdexcept>

std::vector<float> linear(const std::vector<float>& input,
                          const std::vector<float>& weight, std::size_t input_width) {
    if (input_width == 0 || input.size() % input_width != 0 ||
        weight.empty() || weight.size() % input_width != 0) {
        throw std::invalid_argument("Projection inputs and weights must contain whole rows");
    }
    const auto tokens = input.size() / input_width;
    const auto output_width = weight.size() / input_width;
    std::vector<float> output;
    if (tokens > output.max_size() / output_width) {
        throw std::length_error("Projection output is too large");
    }
    output.reserve(tokens * output_width);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t feature = 0; feature < output_width; ++feature) {
            // One weight row tells us how to mix this token's input features.
            float sum = 0.0f;
            for (std::size_t i = 0; i < input_width; ++i) {
                sum += input[token * input_width + i] * weight[feature * input_width + i];
            }
            output.push_back(sum);
        }
    }
    return output;
}
