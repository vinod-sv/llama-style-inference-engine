#include "model/model.h"

#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
using Json = nlohmann::json;

void require(bool valid, const std::string& message) {
    if (!valid) throw std::invalid_argument(message);
}

std::size_t dimension(const Json& root, const char* name) {
    const auto& value = root.at(name);
    require(value.is_number_unsigned() && value > 0 && value <= std::numeric_limits<int>::max(),
            std::string(name) + " must be a positive 32-bit integer");
    return value.get<std::size_t>();
}

float positive_float(const Json& root, const char* name) {
    const auto& value = root.at(name);
    require(value.is_number() && value > 0 && value <= std::numeric_limits<float>::max()
            && value.get<float>() > 0, std::string(name) + " must be positive and finite in FP32");
    return value.get<float>();
}

int token(const Json& value, const char* name, std::size_t vocab_size) {
    require(value.is_number_unsigned() && value < vocab_size,
            std::string(name) + " must be an integer in the vocabulary");
    return value.get<int>();
}
}  // namespace

ModelConfig ModelConfig::load(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open configuration file");
    const auto root = Json::parse(input);
    require(root.is_object(), "Expected a JSON object");
    require(root.at("model_type") == "llama", "Expected model_type llama");
    require(!root.contains("architectures") || root.at("architectures") == Json::array({"LlamaForCausalLM"}),
            "Expected LlamaForCausalLM in architectures");
    require(root.at("hidden_act") == "silu", "Expected hidden_act silu");
    for (const auto name : {"attention_bias", "mlp_bias", "rope_interleaved"}) {
        require(!root.contains(name) || root.at(name) == false, std::string(name) + " must be false");
    }
    for (const auto name : {"rope_scaling", "rope_parameters", "sliding_window"}) {
        require(!root.contains(name) || root.at(name).is_null(), std::string(name) + " is unsupported");
    }

    ModelConfig config{};
    config.vocab_size = dimension(root, "vocab_size");
    config.hidden_size = dimension(root, "hidden_size");
    config.intermediate_size = dimension(root, "intermediate_size");
    config.num_hidden_layers = dimension(root, "num_hidden_layers");
    config.max_position_embeddings = dimension(root, "max_position_embeddings");
    config.num_attention_heads = dimension(root, "num_attention_heads");
    config.num_key_value_heads = root.contains("num_key_value_heads")
        ? dimension(root, "num_key_value_heads") : config.num_attention_heads;
    // Each query head gets an equal slice of the hidden row. RoPE rotates pairs within that slice.
    require(config.hidden_size % config.num_attention_heads == 0, "num_attention_heads must divide hidden_size");
    require(config.head_dim() % 2 == 0, "RoPE requires an even head_dim");
    require(!root.contains("head_dim") || dimension(root, "head_dim") == config.head_dim(),
            "head_dim must equal hidden_size / num_attention_heads");
    // In GQA each KV head serves the same number of query heads.
    require(config.num_attention_heads % config.num_key_value_heads == 0,
            "num_key_value_heads must divide num_attention_heads");
    config.rms_norm_eps = positive_float(root, "rms_norm_eps");
    if (root.contains("rope_theta")) config.rope_theta = positive_float(root, "rope_theta");
    config.tie_word_embeddings = root.value("tie_word_embeddings", false);

    const auto optional_token = [&](const char* name) -> std::optional<int> {
        if (!root.contains(name) || root.at(name).is_null()) return std::nullopt;
        return token(root.at(name), name, config.vocab_size);
    };
    config.bos_token_id = optional_token("bos_token_id");
    config.pad_token_id = optional_token("pad_token_id");
    if (root.contains("eos_token_id") && root.at("eos_token_id").is_array()) {
        require(!root.at("eos_token_id").empty(), "Empty eos_token_id list");
        for (const auto& id : root.at("eos_token_id")) {
            config.eos_token_ids.push_back(token(id, "eos_token_id", config.vocab_size));
        }
    } else if (auto id = optional_token("eos_token_id")) {
        config.eos_token_ids.push_back(*id);
    }
    return config;
}
