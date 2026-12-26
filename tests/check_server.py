"""Smoke-test an owned loopback server with the default checkpoint or --gguf FILE."""

import argparse
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import socket
import subprocess
import time


@contextmanager
def request(port, path, payload=None, status=200, timeout=90):
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            connection.request("POST", path, body, {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != status:
                raise AssertionError(f"{path}: expected HTTP {status}, got {response.status}: {response.read()!r}")
            yield response
    finally:
        connection.close()


@contextmanager
def server(executable, gguf):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [executable, "--port", str(port)]
    if gguf:
        args.extend(["--gguf", gguf])
    with subprocess.Popen(args) as process:
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited during startup with code {process.returncode}")
                try:
                    with request(port, "/health", timeout=1) as response:
                        response.read()
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("Server did not become healthy")
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def check_generation(port, path, payload):
    chat = "messages" in payload
    with request(port, path, payload) as response:
        result = json.load(response)
    choice = result["choices"][0]
    expected = choice["message"]["content"] if chat else choice["text"]
    assert expected and choice["finish_reason"] in ("stop", "length"), result
    usage = result["usage"]
    assert usage["prompt_tokens"] > 0 and 0 < usage["completion_tokens"] <= 2, usage
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], usage

    stream = dict(payload, stream=True, stream_options={"include_usage": True})
    parts, reasons, counts = [], [], []
    with request(port, path, stream) as response:
        assert response.headers.get_content_type() == "text/event-stream", response.headers
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("usage") is not None:
                counts.append(event["usage"])
            for chunk in event["choices"]:
                text = chunk["delta"].get("content") if chat else chunk["text"]
                parts.append(text or "")
                if chunk.get("finish_reason"):
                    reasons.append(chunk["finish_reason"])
        else:
            raise AssertionError(f"{path}: missing [DONE] event")
    assert "".join(parts) == expected, (path, parts, expected)
    assert reasons == [choice["finish_reason"]], (path, reasons, choice)
    assert counts == [usage], (path, counts, usage)
    return expected


def check(port):
    with request(port, "/v1/models") as response:
        model = json.load(response)["data"][0]["id"]
    assert isinstance(model, str) and model
    options = dict(model=model, max_tokens=2, temperature=0)
    chat = dict(options, messages=[{"role": "user", "content": "What is 2 + 2?"}])
    path = "/v1/chat/completions"
    check_generation(port, path, chat)
    raw = dict(options, prompt="The capital of France is")
    completion = check_generation(port, "/v1/completions", raw)
    # The first two tokens vary by quantization. Stop across the token boundary
    # and verify that only the initial space reaches either response.
    assert completion.startswith(" ") and len(completion) > 1, completion
    stop = dict(raw, stop=[completion[1:]])
    check_generation(port, "/v1/completions", stop)
    with request(port, "/v1/completions", stop) as response:
        choice = json.load(response)["choices"][0]
        assert choice["text"] == " " and choice["finish_reason"] == "stop", choice
    history = [{"role": "system", "content": "Answer briefly."},
               {"role": "user", "content": "Name a city."},
               {"role": "assistant", "content": "Paris."},
               {"role": "user", "content": [{"type": "text", "text": "In which country?"}]}]
    check_generation(port, path, dict(options, messages=history))

    tool = {"type": "function", "function": {"name": "example", "parameters": {"type": "object"}}}
    for payload, status in [(b"{", 400), (dict(chat, tools=[tool]), 400),
                            (dict(chat, messages=[]), 400), (dict(chat, max_tokens=-1), 400),
                            (dict(chat, stop=""), 400), (dict(chat, temperature=-0.5), 400),
                            (dict(chat, model=model + "-unknown"), 404)]:
        with request(port, path, payload, status) as response:
            assert json.load(response)["error"]["message"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("--gguf")
    args = parser.parse_args()
    with server(args.executable, args.gguf) as port:
        check(port)
    print("Server health, model listing, chat and completion streams, usage and errors passed.")
