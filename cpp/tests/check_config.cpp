#include "model/model.h"

#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

const char* write_config(const std::string& text) {
    const char* path = "config-test.json";
    std::ofstream output(path);
    output << text;
    output.close();
    check(output.good(), "Cannot write test fixture");
    return path;
}

void expect_invalid(const std::string& text) {
    const auto path = write_config(text);
    try {
        ModelConfig::load(path);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Accepted invalid configuration: " + text);
}
}

int main(int argc, char** argv) try {
    check(argc == 2, "Expected checkpoint config path");
    const auto c = ModelConfig::load(argv[1]);
    check(c.vocab_size == 49152 && c.hidden_size == 576 && c.intermediate_size == 1536 &&
          c.num_hidden_layers == 30 && c.max_position_embeddings == 8192, "Wrong model dimensions");
    check(c.num_attention_heads == 9 && c.num_key_value_heads == 3 && c.head_dim() == 64,
          "Wrong GQA dimensions");
    check(c.tie_word_embeddings && c.rms_norm_eps == 1e-5f && c.rope_theta == 100000.f,
          "Wrong embedding, normalization or RoPE settings");
    check(c.bos_token_id == 1 && c.pad_token_id == 2 && c.eos_token_ids == std::vector<int>{2},
          "Wrong special tokens");

    const std::string base = R"({"model_type":"llama","hidden_act":"silu","vocab_size":8,
        "num_hidden_layers":1,"max_position_embeddings":16,"intermediate_size":12,
        "rms_norm_eps":0.00001,"num_attention_heads":2,)";
    const auto mha = ModelConfig::load(write_config(base + R"("hidden_size":8,"eos_token_id":[0,7]})"));
    check(mha.num_key_value_heads == 2 && mha.eos_token_ids == std::vector<int>{0,7} &&
          !mha.pad_token_id && !mha.tie_word_embeddings && mha.rope_theta == 10000.f, "Wrong defaults");
    expect_invalid("{");
    expect_invalid("{}");
    for (const auto value : {"0", "-2", "8.5", "true", "4294967296", "7", "6"}) {
        expect_invalid(base + R"("hidden_size":)" + value + "}");
    }
    for (const auto field : {R"("num_key_value_heads":0)", R"("num_key_value_heads":3)",
                             R"("head_dim":8)", R"("rope_theta":0)", R"("rope_scaling":{})",
                             R"("attention_bias":true)", R"("eos_token_id":[1,8])",
                             R"("pad_token_id":-1)", R"("tie_word_embeddings":"false")"}) {
        expect_invalid(base + R"("hidden_size":8,)" + field + "}");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
