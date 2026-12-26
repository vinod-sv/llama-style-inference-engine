"""Run one warm-up and five measured two-turn chats in one engine process."""

import re
import statistics
import subprocess
import sys

prompts = "What is gravity?\nExplain it to a child.\n/reset\n"
result = subprocess.run(
    [sys.argv[1], "--interactive", "--stats", "--show-ids", "--max-new-tokens", "8", *sys.argv[2:]],
    input=prompts * 6, capture_output=True, encoding="utf-8",
)
if result.returncode:
    sys.exit(result.stderr)

rows = result.stderr.splitlines()
if len(rows) != 6 * 2 * 3:
    sys.exit(f"Expected prompt IDs, reply IDs and stats for 12 turns. Got {rows!r}")

for turn, label in enumerate(("First turn", "Follow-up")):
    samples = []
    for run in range(6):
        i = run * 6 + turn * 3
        prompt, reply, stats = rows[i:i + 3]
        if [prompt, reply] != rows[turn * 3:turn * 3 + 2]:
            sys.exit(f"{label} token IDs changed on run {run}")
        prefill, decode = map(float, re.findall(r"([\d.]+) tok/s", stats))
        ttft = float(re.search(r"TTFT ([\d.]+) ms", stats)[1])
        reused = int(re.search(r"reused (\d+)", stats)[1])
        if bool(reused) != bool(turn):
            sys.exit(f"Unexpected cache reuse on {label}: {stats}")
        if run:
            samples.append((prefill, decode, ttft))
    prefill, decode, ttft = map(statistics.median, zip(*samples))
    print(f"{label} ({len(prompt.split())} prompt, {reused} reused, {len(reply.split())} generated) "
          f"prefill {prefill:.2f} tok/s, decode {decode:.2f} tok/s, TTFT {ttft:.2f} ms")
