#include "ops/linear.h"

#include <stdexcept>

std::vector<float> linear(const std::vector<float>& input,
                          const std::vector<float>& weight, std::size_t input_width,
                          std::size_t first_token) {
    std::vector<float> output;
    linear(input, weight, input_width, first_token, output);
    return output;
}

void linear(const std::vector<float>& input, const std::vector<float>& weight,
            std::size_t input_width, std::size_t first_token, std::vector<float>& output) {
    if (&output == &input || &output == &weight) {
        throw std::invalid_argument("Projection output must be separate from input and weights");
    }
    if (input_width == 0 || input.size() % input_width != 0 ||
        weight.empty() || weight.size() % input_width != 0) {
        throw std::invalid_argument("Projection inputs and weights must contain whole rows");
    }
    const auto tokens = input.size() / input_width;
    if (first_token > tokens) {
        throw std::out_of_range("Projection starts beyond the input rows");
    }
    const auto output_rows = tokens - first_token;
    const auto output_width = weight.size() / input_width;
    if (output_rows > output.max_size() / output_width) {
        throw std::length_error("Projection output is too large");
    }
    output.clear();
    output.reserve(output_rows * output_width);
    for (std::size_t token = first_token; token < tokens; ++token) {
        for (std::size_t feature = 0; feature < output_width; ++feature) {
            // One weight row tells us how to mix this token's input features.
            float sum = 0.0f;
            for (std::size_t i = 0; i < input_width; ++i) {
                sum += input[token * input_width + i] * weight[feature * input_width + i];
            }
            output.push_back(sum);
        }
    }
}
