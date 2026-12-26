#include "loaders/gguf/gguf.h"
#include "loaders/gguf/checkpoint.h"
#include "loaders/safetensors/checkpoint.h"
#include "inference/conversation.h"
#include "demo_model.h"
#include "tokenizer/smollm2.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include <charconv>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

template<class T>
bool parse_number(std::string_view text, T& value) {
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool sampling_option(std::string_view option, std::string_view value, SamplingConfig& config) {
    if (option == "--temperature") return parse_number(value, config.temperature);
    if (option == "--top-k") return parse_number(value, config.top_k);
    if (option == "--top-p") return parse_number(value, config.top_p);
    if (option == "--seed") return parse_number(value, config.seed);
    return false;
}

bool parse_sampling(int argc, char* argv[], int start, SamplingConfig& config) {
    for (int i = start; i < argc; i += 2) {
        if (i + 1 == argc || !sampling_option(argv[i], argv[i + 1], config)) return false;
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
    const SmolLM2Tokenizer tokenizer(path);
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

static constexpr char text_usage[] =
    "Usage: transformer_inference_engine [--model-dir DIR] (--chat TEXT | --interactive | --complete TEXT)\n"
    "  [--system TEXT (chat modes)] [--context-limit N (interactive)]\n"
    "  [--stats | --no-stats (interactive, defaults on in a terminal)]\n"
    "  [--max-new-tokens N] [--show-ids] [--gguf FILE | --gguf-expanded FILE | [--config FILE] [--weights FILE]]\n"
    "  [--tokenizer FILE] [--tokenizer-config FILE] [--temperature T] [--top-k K] [--top-p P] [--seed N]\n"
    "Use - for UTF-8 stdin. Defaults to greedy decoding with up to 64 new tokens.\n";

static void print_ids(const std::vector<int>& prompt, const std::vector<int>& reply) {
    for (const auto* row : {&prompt, &reply}) {
        for (std::size_t i = 0; i < row->size(); ++i) {
            if (i) std::cerr << ' ';
            std::cerr << (*row)[i];
        }
        std::cerr << '\n';
    }
}

static void print_stats(const ChatReply& reply) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(3)
         << "[stats] prefill " << reply.prefill_tokens() << " tokens in "
         << reply.prefill_seconds * 1000 << " ms (" << reply.prefill_tps() << " tok/s)"
         << " | decode " << reply.decode_steps() << " steps in "
         << reply.decode_seconds * 1000 << " ms (" << reply.decode_tps() << " tok/s)"
         << " | TTFT " << reply.ttft_seconds * 1000 << " ms"
         << " | reused " << reply.reused_tokens << " | context ";
    if (reply.context_limit)
        line << reply.remaining_context() << '/' << reply.context_limit << " left";
    else
        line << "unlimited";
    std::cerr << line.str() << '\n';
}

static void interactive_chat(Conversation& conversation, bool show_ids, std::optional<bool> stats) {
#ifdef _WIN32
    const bool terminal = _isatty(_fileno(stdin)) != 0;
    const bool show_stats = stats.value_or(terminal && _isatty(_fileno(stdout)) && _isatty(_fileno(stderr)));
#else
    const bool terminal = isatty(STDIN_FILENO);
    const bool show_stats = stats.value_or(terminal && isatty(STDOUT_FILENO) && isatty(STDERR_FILENO));
#endif
    if (terminal) std::cerr << "One message per line. Commands: /edit TEXT, /reset, /exit\n";
    std::string line;
    for (;;) {
        if (terminal) std::cerr << "You> ";
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "/exit") break;
        if (line == "/reset") {
            conversation.reset();
            if (terminal) std::cerr << "Conversation reset.\n";
            continue;
        }
        try {
            if (line == "/edit") throw std::invalid_argument("Use /edit TEXT");
            const auto reply = line.rfind("/edit ", 0) == 0
                ? conversation.edit_last(line.substr(6)) : conversation.send(line);
            if (show_ids) print_ids(reply.prompt_ids, reply.reply_ids);
            if (terminal) std::cerr << "Assistant> ";
            std::cout << reply.text << '\n' << std::flush;
            if (show_stats) print_stats(reply);
        } catch (const std::logic_error& error) {
            if (!terminal) throw;
            std::cerr << error.what() << '\n';
        }
    }
}

static void generate_text(int argc, char* argv[]) {
    int next = 1;
    SafeTensorsLoader loader;
    std::optional<GGUFLoader> gguf_loader;
    if (std::string_view(argv[next]) == "--model-dir") {
        if (argc < 4) throw std::invalid_argument(text_usage);
        loader.directory = argv[2];
        next = 3;
    }
    const std::string_view mode = argv[next++];
    const bool interactive = mode == "--interactive";
    const bool chat = mode != "--complete";
    if (!interactive && (next >= argc || (chat && mode != "--chat")))
        throw std::invalid_argument(text_usage);
    std::string prompt = interactive ? "" : argv[next++];
    std::optional<std::string> system;
    std::size_t budget = 64;
    std::size_t context_limit = 0;
    SamplingConfig sampling;
    bool show_ids = false;
    std::optional<bool> stats;
    for (int i = next; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--show-ids") {
            show_ids = true;
            continue;
        }
        if (interactive && (option == "--stats" || option == "--no-stats")) {
            stats = option == "--stats";
            continue;
        }
        if (++i == argc) throw std::invalid_argument(text_usage);
        const auto value = argv[i];
        if (option == "--model-dir") loader.directory = value;
        else if (option == "--gguf" || option == "--gguf-expanded")
            gguf_loader.emplace(value, option == "--gguf-expanded");
        else if (option == "--config") loader.config_file = value;
        else if (option == "--weights") loader.weights_file = value;
        else if (option == "--tokenizer") loader.tokenizer_file = value;
        else if (chat && option == "--tokenizer-config") loader.template_file = value;
        else if (chat && option == "--system") system = value;
        else if (interactive && option == "--context-limit") {
            if (!parse_number(value, context_limit) || !context_limit)
                throw std::invalid_argument("Invalid --context-limit");
        }
        else if (option == "--max-new-tokens") {
            if (!parse_number(value, budget)) throw std::invalid_argument("Invalid --max-new-tokens");
        } else if (!sampling_option(option, value, sampling)) {
            throw std::invalid_argument(text_usage);
        }
    }

    if (loader.directory.empty()) throw std::invalid_argument("Invalid --model-dir");
    if (gguf_loader) {
        if (loader.config_file || loader.weights_file)
            throw std::invalid_argument("--gguf cannot be combined with --config or --weights");
        gguf_loader->directory = loader.directory;
        gguf_loader->tokenizer_file = loader.tokenizer_file;
        gguf_loader->template_file = loader.template_file;
    }
    binary_stdio();
    const auto components = gguf_loader ? load_text_model(*gguf_loader, chat) : load_text_model(loader, chat);
    const auto& model = components.model;
    const auto& tokenizer = *components.tokenizer;
    if (interactive) {
        Conversation conversation(model, tokenizer, *components.chat, system, budget, sampling, context_limit);
        interactive_chat(conversation, show_ids, stats);
        return;
    }
    if (prompt == "-") prompt.assign(std::istreambuf_iterator<char>{std::cin}, {});
    if (chat) {
        std::vector<ChatMessage> messages;
        if (system) messages.push_back({"system", *system});
        messages.push_back({"user", prompt});
        prompt = components.chat->render(messages, true);
    }
    const auto ids = tokenizer.encode(prompt);
    if (ids.empty()) throw std::invalid_argument("Prompt encoded to zero tokens");
    const auto sequence = model.generate(ids, budget, CacheMode::Enabled, sampling);
    const std::vector<int> reply(sequence.begin() + ids.size(), sequence.end());
    if (show_ids) print_ids(ids, reply);
    std::cout << tokenizer.decode(reply, true);
}

static int inspect_gguf(const char* path) try {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error(std::string("Cannot open ") + path);
    const auto file = gguf::read(input);
    std::cout << "GGUF v" << file.version << "  alignment=" << file.alignment
              << "  data_offset=" << file.data_offset << '\n'
              << "Metadata (" << file.metadata.size() << ")\n";
    for (const auto& [key, value] : file.metadata)
        std::cout << "  " << key << " = " << gguf::display(value) << '\n';
    std::cout << "Tensors (" << file.tensors.size() << ")\n";
    for (const auto& t : file.tensors) {
        std::cout << "  " << t.name << "  " << t.type << "  [";
        for (std::size_t i = 0; i < t.dimensions.size(); ++i)
            std::cout << (i ? ", " : "") << t.dimensions[i];
        std::cout << "]  offset=" << t.offset << "  bytes=" << t.size << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

int main(int argc, char* argv[]) {
    const std::string_view option = argc > 1 ? argv[1] : "";
    if (option == "--inspect-gguf" && argc == 3) return inspect_gguf(argv[2]);
    if (option == "--chat" || option == "--complete" || option == "--interactive" || option == "--model-dir") {
        try {
            generate_text(argc, argv);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    const bool render = option == "--render-chat" &&
        (argc == 3 || (argc == 4 && std::string_view(argv[3]) == "--add-generation-prompt"));
    if (render || (argc == 3 && (option == "--encode" || option == "--decode")) ||
        (argc == 4 && option == "--decode" && std::string_view(argv[3]) == "--skip-special-tokens")) {
        try {
            binary_stdio();
            if (render) {
                const SmolLM2ChatTemplate chat(argv[2]);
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
    const bool gguf_logits = option == "--gguf-logits" || option == "--gguf-logits-expanded";
    if ((argc >= 5 && option == "--checkpoint-logits") || (argc >= 4 && gguf_logits)) {
        try {
            std::vector<int> ids;
            for (int i = gguf_logits ? 3 : 4; i < argc; ++i) {
                int id;
                if (!parse_number(argv[i], id) || id < 0) throw std::invalid_argument("Invalid token ID");
                ids.push_back(id);
            }
            const auto model = [&]() {
                if (gguf_logits) return GGUFLoader(argv[2], option == "--gguf-logits-expanded").load_model();
                SafeTensorsLoader loader;
                loader.config_file = argv[2];
                loader.weights_file = argv[3];
                return loader.load_model();
            }();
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
    std::cerr << text_usage << "Usage: transformer_inference_engine [--render-chat TOKENIZER_CONFIG [--add-generation-prompt] | "
                 "--encode TOKENIZER | --decode TOKENIZER [--skip-special-tokens] | "
                 "--checkpoint-logits CONFIG WEIGHTS ID... | --gguf-logits FILE ID... | "
                 "--gguf-logits-expanded FILE ID... | --check-config FILE | --inspect-gguf FILE | ";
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
