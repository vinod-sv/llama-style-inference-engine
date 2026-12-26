#pragma once

#include "loaders/model_loader.h"

#include <nlohmann/json.hpp>
#include <functional>
#include <string>

namespace server {
using Json = nlohmann::json;
inline constexpr char model_id[] = "SmolLM2-135M-Instruct";

struct Request {
    bool chat, stream, include_usage;
    std::vector<int> prompt;
    std::size_t budget;
    SamplingConfig sampling;
    std::vector<std::string> stop;
};

Request parse_request(const TextModel& engine, const Json& body, bool chat);

// Send one JSON event at a time. Returning false cancels the remaining decode.
using Send = std::function<bool(const Json&)>;
bool complete(const TextModel& engine, const Request& request, const Send& send,
              const std::function<bool()>& connected);
}
