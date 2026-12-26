#include "server/completion.h"

#include <algorithm>
#include <atomic>
#include <ctime>
#include <limits>
#include <stdexcept>

namespace server {
namespace {
void require(bool valid, const std::string& message) {
    if (!valid) throw std::invalid_argument(message);
}

std::uint32_t integer(const Json& body, const char* key, std::uint32_t fallback) {
    if (!body.contains(key)) return fallback;
    const auto& n = body.at(key);
    require(n.is_number_unsigned() && n <= std::numeric_limits<std::uint32_t>::max(),
            std::string("Expected a nonnegative integer for ") + key);
    return n.get<std::uint32_t>();
}

std::string chat_prompt(const ChatTemplate& chat, const Json& items) {
    require(items.is_array() && !items.empty(), "Expected a nonempty messages array");
    std::vector<ChatMessage> messages;
    for (const auto& item : items) {
        auto role = item.at("role").get<std::string>();
        if (role == "developer") role = "system";
        require(role == "user" || role == "assistant" || role == "system", "Unsupported message role");
        require(!item.contains("tool_calls") || item.at("tool_calls").empty(), "Tool calls are unsupported");
        const auto& content = item.at("content");
        std::string text;
        if (content.is_array()) {
            for (const auto& part : content) {
                require(part.at("type") == "text", "Only text content is supported");
                text += part.at("text").get<std::string>();
            }
        } else {
            text = content.get<std::string>();
        }
        messages.push_back({role, std::move(text)});
    }
    return chat.render(messages, true);
}

// A stop string can straddle tokens. Retain only suffixes that could still match.
std::size_t safe_prefix(const std::string& text, const std::vector<std::string>& stops, bool& stopped) {
    std::size_t end = text.size();
    for (const auto& stop : stops) end = std::min(end, text.find(stop));
    stopped = end != text.size();
    if (!stopped) {
        for (const auto& stop : stops) {
            for (auto n = std::min(text.size(), stop.size() - 1); n > 0; --n) {
                if (text.compare(text.size() - n, n, stop, 0, n) == 0) {
                    end = std::min(end, text.size() - n);
                    break;
                }
            }
        }
    }
    return end;
}
}

Request parse_request(const TextModel& engine, const Json& body, bool chat) {
    require(body.is_object(), "Expected a JSON object");
    require(integer(body, "n", 1) == 1, "Only n=1 is supported");
    for (const auto key : {"tools", "functions", "response_format", "logit_bias"})
        require(!body.contains(key) || body.at(key).empty(), std::string("Unsupported field: ") + key);
    require(!body.contains("tool_choice") || body.at("tool_choice") == "none", "Tool calls are unsupported");
    Request r{};
    r.chat = chat;
    r.stream = body.value("stream", false);
    r.include_usage = body.contains("stream_options") && body.at("stream_options").value("include_usage", false);
    r.budget = integer(body, "max_completion_tokens", integer(body, "max_tokens", 64));
    require(r.budget > 0, "Token budget must be positive");
    r.sampling.temperature = body.value("temperature", 0.0);
    r.sampling.top_p = body.value("top_p", 1.0);
    r.sampling.top_k = integer(body, "top_k", 0);
    r.sampling.seed = integer(body, "seed", 0);
    // Validate sampling before sending HTTP headers.
    (void)Sampler(r.sampling);
    if (body.contains("stop") && !body.at("stop").is_null()) {
        const auto& stop = body.at("stop");
        if (stop.is_string()) r.stop.push_back(stop.get<std::string>());
        else r.stop = stop.get<std::vector<std::string>>();
        require(r.stop.size() <= 4, "Expected at most four stop strings");
        for (const auto& s : r.stop) require(!s.empty() && s.size() <= 256, "Invalid stop string");
    }
    const auto text = chat ? chat_prompt(*engine.chat, body.at("messages"))
                           : body.at("prompt").get<std::string>();
    r.prompt = engine.tokenizer->encode(text);
    require(!r.prompt.empty(), "Prompt encoded to zero tokens");
    require(r.prompt.size() < engine.model.context_limit(), "Prompt leaves no room for generation");
    r.budget = std::min(r.budget, engine.model.context_limit() - r.prompt.size());
    return r;
}

bool complete(const TextModel& engine, const Request& r, const Send& send,
              const std::function<bool()>& connected) {
    static std::atomic<unsigned long long> serial{0};
    const auto id = std::string(r.chat ? "chatcmpl-" : "cmpl-") + std::to_string(++serial);
    const auto object = r.chat ? (r.stream ? "chat.completion.chunk" : "chat.completion") : "text_completion";
    Json event = {{"id", id}, {"object", object}, {"created", std::time(nullptr)}, {"model", model_id}};
    const auto choice = [&](const Json& content, const Json& reason) {
        Json item = {{"index", 0}, {"finish_reason", reason}};
        if (r.chat) item[r.stream ? "delta" : "message"] = content;
        else item["text"] = content;
        event["choices"] = Json::array({item});
        return send(event);
    };
    if (!connected()) return false;
    if (r.chat && r.stream && !choice({{"role", "assistant"}, {"content", ""}}, nullptr)) return false;

    std::size_t generated = 0;
    std::string pending, result;
    std::vector<int> undecoded;
    bool stopped = false, active = true, reached_eos = false;
    const auto output = [&](const std::string& text) {
        if (text.empty()) return true;
        if (r.stream) return choice(r.chat ? Json{{"content", text}} : Json(text), nullptr);
        result += text;
        return true;
    };
    engine.model.generate_stream(r.prompt, r.budget, r.sampling, [&](int token, bool eos) {
        ++generated;
        reached_eos = eos;
        if (!connected()) return active = false;
        undecoded.push_back(token);
        auto text = engine.tokenizer->decode(undecoded, true);
        // The tokenizer replaces incomplete UTF-8 at the end. Wait for the next
        // token before emitting a possible partial character.
        if (!eos && generated < r.budget && text.size() >= 3 &&
            text.compare(text.size() - 3, 3, "\xef\xbf\xbd") == 0) return true;
        undecoded.clear();
        pending += text;
        const auto n = safe_prefix(pending, r.stop, stopped);
        active = output(pending.substr(0, n));
        pending.erase(0, n);
        return active && !stopped;
    });
    if (!active || (!stopped && !output(pending))) return false;
    const Json usage = {{"prompt_tokens", r.prompt.size()}, {"completion_tokens", generated},
                        {"total_tokens", r.prompt.size() + generated}};
    const auto reason = stopped || reached_eos ? "stop" : "length";
    if (!r.stream) {
        event["usage"] = usage;
        return choice(r.chat ? Json{{"role", "assistant"}, {"content", result}} : Json(result), reason);
    }
    if (!choice(r.chat ? Json::object() : Json(""), reason)) return false;
    if (!r.include_usage) return true;
    event["usage"] = usage;
    event["choices"] = Json::array();
    return send(event);
}
}
