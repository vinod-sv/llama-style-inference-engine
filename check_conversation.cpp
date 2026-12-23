#include "conversation.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Messages = std::vector<ChatMessage>;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void check_history(const Conversation& chat, const Messages& expected) {
    const auto& actual = chat.history();
    require(actual.size() == expected.size(), "Wrong history length");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        require(actual[i].role == expected[i].role && actual[i].content == expected[i].content,
                "History role or content changed");
    }
}

// Run from the repository root with the local SmolLM2 checkpoint.
int main() try {
    const std::string dir = "checkpoints/SmolLM2-135M-Instruct/";
    const auto model = Model::load(dir + "config.json", dir + "model.safetensors");
    const Tokenizer tokenizer(dir + "tokenizer.json");
    const ChatTemplate format(dir + "tokenizer_config.json");
    auto prompt = [&](const Messages& messages) {
        return tokenizer.encode(format.render(messages, true));
    };
    auto check = [&](const auto& turn, const Messages& messages, std::size_t budget,
                     std::size_t reused) {
        const auto ids = prompt(messages);
        require(turn.prompt_ids == ids, "Rendered prompt differs from expected conversation");
        require(turn.reused_tokens == reused, "Unexpected number of cached tokens reused");
        const auto fresh = model.generate(ids, budget);
        const std::vector<int> reply(fresh.begin() + ids.size(), fresh.end());
        require(turn.reply_ids == reply, "Reply IDs differ from fresh generation");
        require(turn.text == tokenizer.decode(reply, true), "Decoded reply differs");
    };

    const ChatMessage a{"system", "Brief."}, b{"system", "Short."};
    Conversation first(model, tokenizer, format, a.content, 2);
    const Messages initial{b, {"user", "Hi"}};
    const Messages latest{b, {"user", "Bye"}};
    const auto limit = prompt(latest).size() + 1;
    Conversation second(model, tokenizer, format, b.content, 1, {}, limit);

    const auto one = first.send("Hello");
    check(one, {a, {"user", "Hello"}}, 2, 0);
    const auto other = second.send("Hi");
    check(other, initial, 1, 0);
    const Messages previous{a, {"user", "Hello"}, {"assistant", one.text}};
    check_history(first, previous);
    const Messages saved{b, {"user", "Hi"}, {"assistant", other.text}};
    // The prompt itself fits exactly, leaving no room for the reserved reply.
    require(prompt({b, {"user", "Bye!"}}).size() == limit, "Expected a full context");
    try {
        second.send("Bye!");
        throw std::runtime_error("Oversized user message accepted");
    } catch (const std::length_error&) {
        check_history(second, saved);
    }

    // The last prediction has not yet been fed back through the decoder.
    const auto processed = one.prompt_ids.size() + one.reply_ids.size() - 1;
    auto full = previous;
    full.push_back({"user", "Why?"});
    check(first.send("Why?"), full, 2, processed);
    full.back().content = "How?";
    const auto edited = first.edit_last("How?");
    check(edited, full, 2, 0);
    full.push_back({"assistant", edited.text});
    check_history(first, full);

    first.reset();
    check_history(first, {a});
    check_history(second, saved);
    check(first.send("Hello"), {a, {"user", "Hello"}}, 2, 0);

    // Only the system, latest question and one reply token fit. Keep the older pair in history.
    const auto trimmed = second.send("Bye");
    check(trimmed, latest, 1, 0);
    auto retained = saved;
    retained.push_back({"user", "Bye"});
    retained.push_back({"assistant", trimmed.text});
    check_history(second, retained);
    std::cout << "Conversation isolation, cache reuse, edits, reset and context checks passed.\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
