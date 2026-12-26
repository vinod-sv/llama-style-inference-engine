#include "server/completion.h"
#include "loaders/gguf/checkpoint.h"
#include "loaders/safetensors/checkpoint.h"

#include <httplib.h>
#include <charconv>
#include <iostream>
#include <mutex>
#include <stdexcept>

namespace {
using server::Json;
using httplib::Request;
using httplib::Response;

void reply(Response& res, const Json& body) {
    res.set_content(body.dump(), "application/json");
}

void error(Response& res, int status, const std::string& message) {
    res.status = status;
    reply(res, {{"error", {{"message", message}, {"type", status >= 500 ? "server_error" : "invalid_request_error"},
                           {"param", nullptr}, {"code", nullptr}}}});
}

void serve(const TextModel& engine, int port) {
    std::mutex inference;
    httplib::Server http;
    http.new_task_queue = [] { return new httplib::ThreadPool(4, 4, 16); };
    http.set_payload_max_length(1024 * 1024);
    http.set_read_timeout(10);
    http.set_write_timeout(10);
    http.Get("/health", [](const Request&, Response& res) { reply(res, {{"status", "ok"}}); });
    http.Get("/v1/models", [](const Request&, Response& res) {
        const Json model = {{"id", server::model_id}, {"object", "model"}, {"created", 0}, {"owned_by", "local"}};
        reply(res, {{"object", "list"}, {"data", Json::array({model})}});
    });

    const auto generate = [&](const Request& req, Response& res) {
        const auto host = req.get_header_value("Host");
        const auto suffix = ":" + std::to_string(port);
        if (host != "127.0.0.1" + suffix && host != "localhost" + suffix &&
            host != "127.0.0.1" && host != "localhost")
            return error(res, 403, "Expected a local host");
        if (req.get_header_value("Content-Type").find("application/json") != 0)
            return error(res, 415, "Expected application/json");
        try {
            const auto body = Json::parse(req.body);
            if (!body.contains("model") || !body.at("model").is_string())
                return error(res, 400, "Missing model ID");
            if (body.at("model") != server::model_id) return error(res, 404, "Unknown model");
            auto request = server::parse_request(engine, body, req.path == "/v1/chat/completions");
            if (!request.stream) {
                std::lock_guard<std::mutex> lock(inference);
                server::complete(engine, request, [&](const Json& data) {
                    reply(res, data);
                    return true;
                }, [&] { return !req.is_connection_closed(); });
                return;
            }
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream",
                [&engine, &inference, request = std::move(request)](std::size_t, httplib::DataSink& sink) {
                    std::lock_guard<std::mutex> lock(inference);
                    const auto write = [&](const std::string& text) {
                        return sink.write(text.data(), text.size());
                    };
                    try {
                        const auto send = [&](const Json& event) { return write("data: " + event.dump() + "\n\n"); };
                        if (!server::complete(engine, request, send, sink.is_writable)) return false;
                        if (!write("data: [DONE]\n\n")) return false;
                        sink.done();
                        return true;
                    } catch (const std::exception& e) {
                        std::cerr << "Stream failed: " << e.what() << '\n';
                        return false;
                    }
                });
        } catch (const Json::exception&) {
            error(res, 400, "Invalid JSON or missing or mistyped field");
        } catch (const std::invalid_argument& e) {
            error(res, 400, e.what());
        } catch (const std::exception& e) {
            std::cerr << "Generation failed: " << e.what() << '\n';
            error(res, 500, "Generation failed");
        }
    };
    http.Post("/v1/chat/completions", generate);
    http.Post("/v1/completions", generate);
    if (!http.bind_to_port("127.0.0.1", port)) throw std::runtime_error("Cannot bind to port " + std::to_string(port));
    std::cout << "Serving " << server::model_id << " at http://127.0.0.1:" << port << "/v1" << std::endl;
    if (!http.listen_after_bind()) throw std::runtime_error("Server stopped unexpectedly");
}
}

int main(int argc, char** argv) try {
    const char* usage = "Usage: transformer_inference_server [--model-dir DIR] [--gguf FILE] [--port PORT]";
    int port = 8080;
    SafeTensorsLoader loader;
    std::optional<GGUFLoader> gguf_loader;
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        if (++i == argc) throw std::invalid_argument(usage);
        const std::string value = argv[i];
        if (opt == "--model-dir") loader.directory = value;
        else if (opt == "--gguf") gguf_loader.emplace(value);
        else if (opt == "--port") {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, port);
            if (parsed.ec != std::errc{} || parsed.ptr != end || port < 1 || port > 65535)
                throw std::invalid_argument("Invalid port");
        } else throw std::invalid_argument(usage);
    }
    if (gguf_loader) gguf_loader->directory = loader.directory;
    const auto engine = gguf_loader ? load_text_model(*gguf_loader, true) : load_text_model(loader, true);
    serve(engine, port);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
