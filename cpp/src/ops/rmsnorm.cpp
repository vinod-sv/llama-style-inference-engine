#include "ops/rmsnorm.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

std::vector<float> rmsnorm(const std::vector<float>& input,
                           const std::vector<float>& scale, float epsilon) {
    std::vector<float> output;
    rmsnorm(input, scale, epsilon, output);
    return output;
}

void rmsnorm(const std::vector<float>& input, const std::vector<float>& scale,
             float epsilon, std::vector<float>& output) {
    if (&output == &scale) {
        throw std::invalid_argument("RMSNorm output must be separate from the scale");
    }
    const std::size_t width = scale.size();
    if (width == 0 || input.size() % width != 0) {
        throw std::invalid_argument("Each token needs one value per RMSNorm scale");
    }
    if (!std::isfinite(epsilon) || epsilon <= 0.0f) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    }

    const bool in_place = &output == &input;
    if (!in_place) {
        output.clear();
        output.reserve(input.size());
    }
    for (std::size_t row = 0; row < input.size(); row += width) {
        float sum_squares = 0.0f;
        for (std::size_t col = 0; col < width; ++col) {
            const float value = input[row + col];
            sum_squares += value * value;
        }
        // Each token has its own RMS. Epsilon keeps an all-zero row well-defined.
        const float mean_square = sum_squares / static_cast<float>(width);
        const float inverse_rms = 1.0f / std::sqrt(mean_square + epsilon);
        for (std::size_t col = 0; col < width; ++col) {
            // The row's RMS is complete, so each feature can replace its original.
            const float value = input[row + col] * inverse_rms * scale[col];
            if (in_place) {
                output[row + col] = value;
            } else {
                output.push_back(value);
            }
        }
    }
}
