#pragma once

#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

// A matrix owns either FP32 rows or complete blocks. The loader supplies the
// block decoder so operators need no knowledge of checkpoint formats.
class WeightMatrix {
public:
    using Expand = void (*)(const unsigned char*, float*);
    static constexpr std::size_t max_block = 256;

    WeightMatrix() = default;
    WeightMatrix(std::vector<float> values) : dense_(std::move(values)) {}
    WeightMatrix(std::initializer_list<float> values) : dense_(values) {}
    WeightMatrix(std::vector<unsigned char> data, std::size_t elements, std::size_t bytes, Expand expand)
        : data_(std::move(data)), elements_(elements), bytes_(bytes), expand_(expand) {
        if (!expand || !elements || elements > max_block || !bytes || data_.empty() ||
            data_.size() % bytes || data_.size() / bytes > dense_.max_size() / elements)
            throw std::invalid_argument("Invalid packed weight layout");
    }

    bool packed() const { return expand_ != nullptr; }
    std::size_t size() const { return packed() ? data_.size() / bytes_ * elements_ : dense_.size(); }
    bool empty() const { return !size(); }
    std::size_t block_size() const { return elements_; }
    void expand_block(std::size_t index, float* out) const {
        expand_(data_.data() + index * bytes_, out);
    }
    const std::vector<float>& dense() const {
        if (packed()) throw std::logic_error("Expected FP32 weights");
        return dense_;
    }
    void scale_dense(float factor) {
        if (packed()) throw std::logic_error("Expected FP32 weights");
        for (auto& v : dense_) v *= factor;
    }

private:
    std::vector<float> dense_;
    std::vector<unsigned char> data_;
    std::size_t elements_ = 1, bytes_ = 0;
    Expand expand_ = nullptr;
};
