#include "chat_template.h"
#include "demo_model.h"
#include "tokenizer.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include <charconv>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>

template<class T>
bool parse_number(std::string_view text, T& value) {
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool parse_sampling(int argc, char* argv[], int start, SamplingConfig& config) {
    for (int i = start; i < argc; i += 2) {
        if (i + 1 == argc) return false;
        const std::string_view option = argv[i];
        const auto value = argv[i + 1];
        if (option == "--temperature" && parse_number(value, config.temperature)) continue;
        if (option == "--top-k" && parse_number(value, config.top_k)) continue;
        if (option == "--top-p" && parse_number(value, config.top_p)) continue;
        if (option == "--seed" && parse_number(value, config.seed)) continue;
        return false;
    }
    return true;
}

template<class T>
void print_rows(const std::vector<T>& rows, std::size_t width) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
        std::cout << rows[i] << ((i + 1) % width == 0 ? '\n' : ' ');
    }
}

static void binary_stdio() {
#ifdef _WIN32
    // Preserve CRLF and control bytes in redirected UTF-8 text.
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

static void tokenize(const std::string& path, bool encode, bool skip_special) {
    const Tokenizer tokenizer(path);
    if (encode) {
        const std::string text(std::istreambuf_iterator<char>{std::cin}, {});
        const auto ids = tokenizer.encode(text);
        print_rows(ids, ids.size());
    } else {
        std::vector<int> ids;
        std::string field;
        while (std::cin >> field) {
            int id;
            if (!parse_number(field, id)) throw std::invalid_argument("Expected integer token IDs");
            ids.push_back(id);
        }
        std::cout << tokenizer.decode(ids, skip_special);
    }
}

int main(int argc, char* argv[]) {
    const std::string_view option = argc > 1 ? argv[1] : "";
    const bool render = option == "--render-chat" &&
        (argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--add-generation-prompt"));
    if (render || (argc == 3 && (option == "--encode" || option == "--decode")) ||
        (argc == 4 && option == "--decode" && std::string_view(argv[3]) == "--skip-special-tokens")) {
        try {
            binary_stdio();
            if (render) {
                const ChatTemplate chat(argv[2]);
                std::cout << chat.render(read_messages(std::cin), argc == 4);
            } else {
                tokenize(argv[2], option == "--encode", argc == 4);
            }
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    // Print enough digits for the Python checker to recover each FP32 value exactly.
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (argc >= 5 && std::string_view(argv[1]) == "--checkpoint-logits") {
        try {
            std::vector<int> ids;
            for (int i = 4; i < argc; ++i) {
                int id;
                if (!parse_number(argv[i], id) || id < 0) throw std::invalid_argument("Invalid token ID");
                ids.push_back(id);
            }
            const auto model = Model::load(argv[2], argv[3]);
            DecodeState state;
            print_rows(model.next_logits(ids, state), model.vocab_size());
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc == 3 && std::string_view(argv[1]) == "--check-config") {
        try {
            const auto config = ModelConfig::load(argv[2]);
            std::cout << "Llama: " << config.num_hidden_layers << " layers, "
                      << config.hidden_size << " hidden, " << config.num_attention_heads
                      << " query heads, " << config.num_key_value_heads << " KV heads, "
                      << config.head_dim() << " features per head, "
                      << config.max_position_embeddings << " context tokens\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << argv[2] << ": " << error.what() << '\n';
            return 1;
        }
    }
    const Model model = make_demo_model();
    const auto width = model.hidden_size();
    // Token 2 starts with the same embedding at positions 0 and 2, but its context differs.
    const std::vector<int> token_ids = {2, 0, 2, 1};
    // Defer lookup until a stage requests it. --forward embeds the IDs itself.
    const auto embeddings = [&] { return model.embed_tokens(token_ids); };
    if (argc == 1) {
        print_rows(embeddings(), width);
        return 0;
    }

    // Layer options inspect layer 0. Model options run the whole stack.
    const DecoderLayer& layer = model.layer(0);
    std::size_t new_tokens = 0;
    SamplingConfig sampling;
    struct Command {
        std::string_view option;
        std::function<void()> run;
        bool takes_count = false;
        bool accepts_sampling = false;
    };
    // argv[1] selects one callback. The layer computes the prerequisites for
    // that stage, so --weights also runs RMSNorm, Q/K projection, RoPE and scoring.
    const Command commands[] = {
        {"--rmsnorm", [&] { print_rows(layer.normalize_for_attention(embeddings()), width); }},
        {"--qkv", [&] {
            const auto qkv = layer.project_qkv(embeddings());
            print_rows(qkv.qk.queries, width);
            print_rows(qkv.qk.keys, width);
            print_rows(qkv.values, width);
        }},
        {"--rope", [&] {
            const auto qk = layer.rotary_query_key(embeddings());
            print_rows(qk.queries, width);
            print_rows(qk.keys, width);
        }},
        // Scores and weights have one column per key token.
        {"--scores", [&] { print_rows(layer.attention_scores(embeddings()), token_ids.size()); }},
        {"--weights", [&] { print_rows(layer.attention_weights(embeddings()), token_ids.size()); }},
        {"--attention", [&] { print_rows(layer.attention_output(embeddings()), width); }},
        {"--o-proj", [&] { print_rows(layer.project_attention_output(embeddings()), width); }},
        {"--residual", [&] { print_rows(layer.attention_residual(embeddings()), width); }},
        {"--post-attention-rmsnorm", [&] { print_rows(layer.normalize_for_ffn(embeddings()), width); }},
        {"--gate", [&] { print_rows(layer.project_gate(embeddings()), model.intermediate_size()); }},
        {"--up", [&] { print_rows(layer.project_up(embeddings()), model.intermediate_size()); }},
        {"--swiglu", [&] { print_rows(layer.swiglu_output(embeddings()), model.intermediate_size()); }},
        {"--ffn", [&] { print_rows(layer.ffn_output(embeddings()), width); }},
        {"--ffn-residual", [&] { print_rows(layer.forward(embeddings()), width); }},
        {"--forward", [&] { print_rows(model.forward(token_ids), width); }},
        {"--final-rmsnorm", [&] { print_rows(model.final_rmsnorm(token_ids), width); }},
        {"--logits", [&] { print_rows(model.logits(token_ids), model.vocab_size()); }},
        {"--next-token", [&] { std::cout << model.greedy_next_token(token_ids) << '\n'; }},
        {"--probabilities", [&] {
            DecodeState state;
            print_rows(Sampler(sampling).probabilities(model.next_logits(token_ids, state)), model.vocab_size());
        }, false, true},
        {"--generate", [&] {
            const auto sequence = model.generate(token_ids, new_tokens, CacheMode::Enabled, sampling);
            for (auto i = token_ids.size(); i < sequence.size(); ++i) {
                if (i != token_ids.size()) {
                    std::cout << ' ';
                }
                std::cout << sequence[i];
            }
            std::cout << '\n';
        }, true, true},
    };

    for (const auto& command : commands) {
        if (command.option != argv[1]) continue;
        if (command.takes_count && (argc < 3 || !parse_number(argv[2], new_tokens))) break;
        const int start = command.takes_count ? 3 : 2;
        if (argc > start && (!command.accepts_sampling || !parse_sampling(argc, argv, start, sampling))) break;
        try {
            command.run();
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }

    // Generate usage from the same table so new options appear automatically.
    std::cerr << "Usage: transformer_inference_engine [--render-chat TOKENIZER_CONFIG [--add-generation-prompt] | "
                 "--encode TOKENIZER | --decode TOKENIZER [--skip-special-tokens] | "
                 "--checkpoint-logits CONFIG WEIGHTS ID... | --check-config FILE | ";
    const char* separator = "";
    for (const auto& command : commands) {
        std::cerr << separator << command.option;
        if (command.takes_count) {
            std::cerr << " N";
        }
        separator = " | ";
    }
    std::cerr << "]\nFor --generate and --probabilities: [--temperature T] [--top-k K] "
                 "[--top-p P] [--seed N]\nTemperature defaults to 0 (greedy).\n";
    return 1;
}
