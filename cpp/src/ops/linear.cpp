#include "ops/linear.h"

#include <stdexcept>

std::vector<float> linear(const std::vector<float>& input, const WeightMatrix& weight,
                          std::size_t input_width, std::size_t first_token) {
    std::vector<float> output;
    linear(input, weight, input_width, first_token, output);
    return output;
}

void linear(const std::vector<float>& input, const WeightMatrix& weight,
            std::size_t width, std::size_t first_token, std::vector<float>& output) {
    if (!weight.packed()) return linear(input, weight.dense(), width, first_token, output);
    const auto block = weight.block_size();
    if (&output == &input || !width || width % block || input.size() % width || weight.size() % width)
        throw std::invalid_argument("Invalid packed projection rows or output");
    const auto tokens = input.size() / width;
    if (first_token > tokens) throw std::out_of_range("Projection starts beyond the input rows");
    const auto features = weight.size() / width;
    if (tokens - first_token > output.max_size() / features)
        throw std::length_error("Projection output is too large");
    output.assign((tokens - first_token) * features, 0.0f);
    if (output.empty()) return;

    // Unpack each block once across all prompt tokens. Accumulate columns in
    // the same order as the dense dot product to preserve FP32 rounding.
    float values[WeightMatrix::max_block];
    std::size_t index = 0;
    for (std::size_t row = 0; row < features; ++row) {
        for (std::size_t col = 0; col < width; col += block) {
            weight.expand_block(index++, values);
            for (std::size_t t = first_token; t < tokens; ++t) {
                const auto* x = input.data() + t * width + col;
                auto& sum = output[(t - first_token) * features + row];
                float partial = sum;
                for (std::size_t j = 0; j < block; ++j) partial += x[j] * values[j];
                sum = partial;
            }
        }
    }
}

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
