#pragma once

#include <cstddef>
#include <fstream>
#include <map>
#include <string>
#include <vector>

// Validate the whole single-file index first, then read each requested tensor once.
class SafeTensors {
public:
    explicit SafeTensors(const std::string& path);
    bool contains(const std::string& name) const;
    std::vector<float> take(const std::string& name, const std::vector<std::size_t>& shape);
    void require_empty() const;

private:
    struct Tensor {
        std::string dtype;
        std::vector<std::size_t> shape;
        std::streamoff position;
        std::size_t count;
    };
    std::ifstream input_;
    std::map<std::string, Tensor> tensors_;
};
