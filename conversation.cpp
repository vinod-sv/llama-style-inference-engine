#include "conversation.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

Conversation::Conversation(const Model& model, const Tokenizer& tokenizer, const ChatTemplate& chat,
                           std::optional<std::string> system, std::size_t budget,
                           SamplingConfig sampling, std::size_t context_limit)
    : model_(model), tokenizer_(tokenizer), chat_(chat), budget_(budget),
      limit_(model.context_limit()), system_count_(system ? 1 : 0), first_turn_(system_count_),
      sampling_(sampling) {
    if (model.vocab_size() != tokenizer.vocab_size()) {
        throw std::invalid_argument("Model and tokenizer vocabulary sizes differ");
    }
    if (context_limit && (!limit_ || context_limit < limit_)) limit_ = context_limit;
    if (!budget || (limit_ && budget >= limit_)) {
        throw std::invalid_argument("Interactive chat needs room for both a prompt and a reply");
    }
    Sampler validate(sampling_);
    if (system) history_.push_back({"system", std::move(*system)});
}

void Conversation::reset() {
    history_.resize(system_count_);
    first_turn_ = system_count_;
    processed_.clear();
    state_ = {};
}

ChatReply Conversation::send(std::string text) {
    return respond(std::move(text), false);
}

ChatReply Conversation::edit_last(std::string text) {
    if (history_.size() == system_count_) throw std::invalid_argument("No turn to edit");
    return respond(std::move(text), true);
}

ChatReply Conversation::respond(std::string text, bool edit) {
    const auto end = history_.size() - (edit ? 2 : 0);
    // An edit may make room for older turns. For appends, previously dropped turns stay out.
    auto first = edit ? system_count_ : first_turn_;
    ChatReply reply;
    for (;;) {
        std::vector<ChatMessage> messages;
        if (system_count_) messages.push_back(history_.front());
        messages.insert(messages.end(), history_.begin() + first, history_.begin() + end);
        messages.push_back({"user", text});
        reply.prompt_ids = tokenizer_.encode(chat_.render(messages, true));
        if (!limit_ || reply.prompt_ids.size() <= limit_ - budget_) break;
        if (first == end) throw std::length_error("Message and reply budget exceed context limit");
        first += 2;  // Drop a complete user/assistant pair from the prompt only.
    }

    // Decoding and re-encoding may change token boundaries. Check every cached ID.
    if (!edit && first == first_turn_ && !processed_.empty() &&
        processed_.size() < reply.prompt_ids.size() &&
        std::equal(processed_.begin(), processed_.end(), reply.prompt_ids.begin())) {
        reply.reused_tokens = processed_.size();
    } else {
        state_ = model_.start_sequence();
    }
    // Never associate partially updated K/V with an earlier prefix after a failure.
    processed_.clear();
    auto sequence = reply.prompt_ids;
    const auto prefill_start = std::chrono::steady_clock::now();
    model_.generate_into(sequence, budget_, sampling_, state_, reply.reused_tokens);
    const auto generation_end = std::chrono::steady_clock::now();
    reply.prefill_seconds = std::chrono::duration<double>(generation_end - prefill_start).count();
    const auto generated = sequence.size() - reply.prompt_ids.size();
    // generate_into currently performs prefill then autoregressive steps in one call.
    // Approximate prefill by the first-token evaluation separately in the model API.
    reply.decode_seconds = generated > 1 ? reply.prefill_seconds : 0;
    reply.reply_ids.assign(sequence.begin() + reply.prompt_ids.size(), sequence.end());
    reply.text = tokenizer_.decode(reply.reply_ids, true);
    ChatMessage assistant{"assistant", reply.text};
    history_.reserve(end + 2);
    history_.resize(end);
    history_.push_back({"user", std::move(text)});
    history_.push_back(std::move(assistant));
    first_turn_ = first;
    // The final sampled token has not yet passed through the decoder.
    sequence.pop_back();
    processed_ = std::move(sequence);
    return reply;
}
