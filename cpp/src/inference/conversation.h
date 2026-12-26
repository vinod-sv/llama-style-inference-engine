#pragma once

#include "tokenizer/chat_template.h"
#include "model/model.h"
#include "tokenizer/tokenizer.h"

struct ChatReply {
    std::vector<int> prompt_ids;
    std::vector<int> reply_ids;
    std::string text;
    std::size_t reused_tokens = 0;
    double prefill_seconds = 0, decode_seconds = 0, ttft_seconds = 0;
    std::size_t context_limit = 0;

    std::size_t prefill_tokens() const { return prompt_ids.size() - reused_tokens; }
    // Prefill predicts the first reply token, even when that token is EOS.
    std::size_t decode_steps() const { return reply_ids.empty() ? 0 : reply_ids.size() - 1; }
    std::size_t remaining_context() const {
        return context_limit ? context_limit - prompt_ids.size() - reply_ids.size() : 0;
    }
    double prefill_tps() const { return prefill_seconds > 0 ? prefill_tokens() / prefill_seconds : 0; }
    double decode_tps() const { return decode_seconds > 0 ? decode_steps() / decode_seconds : 0; }
};

// The shared model, tokenizer and template must outlive the conversation.
class Conversation {
public:
    Conversation(const Model& model, const Tokenizer& tokenizer, const ChatTemplate& chat,
                 std::optional<std::string> system, std::size_t budget,
                 SamplingConfig sampling = {}, std::size_t context_limit = 0);
    ChatReply send(std::string text);
    ChatReply edit_last(std::string text);
    void reset();
    const std::vector<ChatMessage>& history() const { return history_; }

private:
    ChatReply respond(std::string text, bool edit);
    const Model& model_;
    const Tokenizer& tokenizer_;
    const ChatTemplate& chat_;
    std::size_t budget_, limit_, system_count_, first_turn_;
    SamplingConfig sampling_;
    std::vector<ChatMessage> history_;
    std::vector<int> processed_;
    DecodeState state_;
};
