#include "loaders/gguf/checkpoint.h"
#include "loaders/float_weights.h"
#include "loaders/gguf/gguf.h"
#include "loaders/gguf/quantized.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("GGUF: " + reason);
}

template<class T>
const T& field(const gguf::Index& file, const std::string& key) {
    const auto it = file.metadata.find(key);
    require(it != file.metadata.end(), "missing " + key);
    const auto* value = std::get_if<T>(&it->second);
    require(value != nullptr, "wrong metadata type for " + key);
    return *value;
}

ModelConfig llama_config(const gguf::Index& file, std::uint64_t vocab) {
    const auto has = [&](const char* key) { return file.metadata.count(key) != 0; };
    const auto dimension = [&](const char* key) {
        const auto n = field<std::uint32_t>(file, key);
        require(n && n <= std::numeric_limits<int>::max(), std::string("invalid ") + key);
        return n;
    };
    const auto positive = [&](const char* key) {
        const float x = field<float>(file, key);
        require(x > 0 && std::isfinite(x), std::string("invalid ") + key);
        return x;
    };
    require(field<std::string>(file, "general.architecture") == "llama", "expected llama architecture");
    require(!has("llama.rope.scaling.type") || field<std::string>(file, "llama.rope.scaling.type") == "none",
            "scaled RoPE is unsupported");
    require(!has("llama.attention.sliding_window") && !has("llama.rope.scale_linear"),
            "sliding attention and scaled RoPE are unsupported");

    ModelConfig c{};
    require(vocab <= std::numeric_limits<int>::max(), "vocabulary too large");
    c.vocab_size = vocab;
    if (has("llama.vocab_size")) require(dimension("llama.vocab_size") == vocab, "vocabulary mismatch");
    if (has("tokenizer.ggml.tokens"))
        require(field<gguf::ArrayInfo>(file, "tokenizer.ggml.tokens").count == vocab, "token count mismatch");
    c.hidden_size = dimension("llama.embedding_length");
    c.intermediate_size = dimension("llama.feed_forward_length");
    c.num_hidden_layers = dimension("llama.block_count");
    c.max_position_embeddings = dimension("llama.context_length");
    c.num_attention_heads = dimension("llama.attention.head_count");
    c.num_key_value_heads = has("llama.attention.head_count_kv")
        ? dimension("llama.attention.head_count_kv") : c.num_attention_heads;
    require(c.hidden_size % c.num_attention_heads == 0 && c.head_dim() % 2 == 0 &&
            c.num_attention_heads % c.num_key_value_heads == 0, "invalid attention dimensions");
    for (const auto key : {"llama.rope.dimension_count", "llama.attention.key_length", "llama.attention.value_length"})
        require(!has(key) || dimension(key) == c.head_dim(), std::string("unsupported ") + key);
    c.rms_norm_eps = positive("llama.attention.layer_norm_rms_epsilon");
    if (has("llama.rope.freq_base")) c.rope_theta = positive("llama.rope.freq_base");
    const auto token = [&](const char* key) {
        const auto id = field<std::uint32_t>(file, key);
        require(id < vocab, std::string("invalid ") + key);
        return static_cast<int>(id);
    };
    if (has("tokenizer.ggml.bos_token_id")) c.bos_token_id = token("tokenizer.ggml.bos_token_id");
    if (has("tokenizer.ggml.padding_token_id")) c.pad_token_id = token("tokenizer.ggml.padding_token_id");
    if (has("tokenizer.ggml.eos_token_id")) c.eos_token_ids.push_back(token("tokenizer.ggml.eos_token_id"));
    return c;
}

// GGUF Llama stores adjacent rotary pairs [x0,y0,x1,y1,...]. Our RoPE kernel
// pairs the two halves [x0,x1,...,y0,y1,...]. Reorder projection rows per head.
template<class T>
void split_pairs(std::vector<T>& weights, std::size_t width, std::size_t dim) {
    std::vector<T> head(width * dim);
    for (std::size_t base = 0; base < weights.size(); base += head.size()) {
        for (std::size_t row = 0; row < dim; ++row) {
            const auto dest = row / 2 + (row % 2) * (dim / 2);
            std::copy_n(weights.data() + base + row * width, width, head.data() + dest * width);
        }
        std::copy(head.begin(), head.end(), weights.data() + base);
    }
}
}

Model GGUFLoader::load_model() const {
    std::ifstream input(path_, std::ios::binary);
    require(input.is_open(), "cannot open " + path_);
    const auto file = gguf::read(input);
    std::map<std::string, const gguf::Tensor*> tensors;
    for (const auto& t : file.tensors) {
        if (t.type.front() == 'Q') gguf::block_layout(t.type);
        tensors.emplace(t.name, &t);
    }
    const auto table = tensors.find("token_embd.weight");
    require(table != tensors.end() && table->second->dimensions.size() == 2, "expected embedding matrix");
    auto c = llama_config(file, table->second->dimensions[1]);
    c.tie_word_embeddings = !tensors.count("output.weight");

    // GGML lists contiguous dimensions first. Linear rows [out, in] have
    // dimensions {in, out} on disk and need no matrix transpose.
    const auto find_tensor = [&](const std::string& name, const std::vector<std::uint64_t>& shape)
        -> const gguf::Tensor& {
        const auto it = tensors.find(name);
        require(it != tensors.end(), "missing " + name);
        const auto& t = *it->second;
        require(t.dimensions == shape, "unexpected shape for " + name);
        input.seekg(file.data_offset + t.offset);
        // The index already verified complete blocks and their byte ranges.
        tensors.erase(it);
        return t;
    };
    const auto read_dense = [&](const gguf::Tensor& t) {
        if (t.type.front() == 'Q') return gguf::read_quantized(input, t.type, t.size);
        const auto count = t.size / (t.type == "F32" ? 4 : 2);
        require(count <= std::vector<float>().max_size(), "tensor too large");
        return read_float_weights(input, t.type, static_cast<std::size_t>(count));
    };
    const auto take = [&](const std::string& name, const std::vector<std::uint64_t>& shape,
                          bool rotary = false) -> WeightMatrix {
        const auto& t = find_tensor(name, shape);
        if (expand_ || t.type.front() != 'Q') {
            auto values = read_dense(t);
            if (rotary) split_pairs(values, c.hidden_size, c.head_dim());
            return WeightMatrix(std::move(values));
        }
        const auto layout = gguf::block_layout(t.type);
        require(t.size <= std::vector<unsigned char>().max_size(), "tensor too large");
        std::vector<unsigned char> bytes(static_cast<std::size_t>(t.size));
        require(bool(input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())), "truncated " + name);
        for (std::size_t offset = 0; offset < bytes.size(); offset += layout.bytes)
            gguf::validate_block(layout, bytes.data() + offset);
        // Permute complete packed rows, keeping each block's scale with its values.
        if (rotary) split_pairs(bytes, c.hidden_size / layout.elements * layout.bytes, c.head_dim());
        return WeightMatrix(std::move(bytes), layout.elements, layout.bytes, layout.expand);
    };
    const auto width = c.hidden_size, kv = c.num_key_value_heads * c.head_dim(), ffn = c.intermediate_size;
    auto embeddings = take("token_embd.weight", {width, c.vocab_size});
    auto norm = read_dense(find_tensor("output_norm.weight", {width}));
    WeightMatrix head;
    if (!c.tie_word_embeddings) head = take("output.weight", {width, c.vocab_size});
    std::vector<DecoderLayerWeights> layers;
    for (std::size_t i = 0; i < c.num_hidden_layers; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        auto& layer = layers.emplace_back();
        layer.pre_attention_rmsnorm_scale = read_dense(find_tensor(prefix + "attn_norm.weight", {width}));
        layer.q_proj = take(prefix + "attn_q.weight", {width, width}, true);
        layer.k_proj = take(prefix + "attn_k.weight", {width, kv}, true);
        layer.v_proj = take(prefix + "attn_v.weight", {width, kv});
        layer.o_proj = take(prefix + "attn_output.weight", {width, width});
        layer.post_attention_rmsnorm_scale = read_dense(find_tensor(prefix + "ffn_norm.weight", {width}));
        layer.gate_proj = take(prefix + "ffn_gate.weight", {width, ffn});
        layer.up_proj = take(prefix + "ffn_up.weight", {width, ffn});
        layer.down_proj = take(prefix + "ffn_down.weight", {ffn, width});
    }
    if (!tensors.empty()) throw std::runtime_error("GGUF: unexpected tensor " + tensors.begin()->first);
    return Model(std::move(c), std::move(embeddings), std::move(layers), std::move(norm), std::move(head));
}
