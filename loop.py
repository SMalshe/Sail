"""Send each prompt to one or both backends, pair the input with the output(s),
and append it to results.jsonl for evaluation.

    export ANTHROPIC_API_KEY=sk-ant-...  GROQ_API_KEY=gsk_...
    python loop.py [--both|--local|--cloud] [--judge] "your prompt" [...]   # or: prompts.txt

Backends: "local" = Llama 70B via Groq (the main open-model backend); "cloud" = Claude.
"""

import asyncio
import json
import os
import sys
import time
from functools import cache

from anthropic import AsyncAnthropic
from groq import AsyncGroq

CLOUD_MODEL = os.getenv("CLOUD_MODEL", "claude-opus-4-8")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))


# Clients are built lazily so running one backend doesn't require the other's key.
@cache
def _anthropic() -> AsyncAnthropic:
    return AsyncAnthropic()  # reads ANTHROPIC_API_KEY


@cache
def _groq() -> AsyncGroq:
    return AsyncGroq()  # reads GROQ_API_KEY


async def groq(prompt: str) -> str:
    resp = await _groq().chat.completions.create(
        model=GROQ_MODEL, max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


async def cloud(prompt: str) -> str:
    # Streamed so long outputs don't hit HTTP timeouts.
    async with _anthropic().messages.stream(
        model=CLOUD_MODEL, max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = await stream.get_final_message()
    return "".join(b.text for b in msg.content if b.type == "text")


# label -> (model id, generator). "local" is the Groq-served open model; "cloud" is Claude.
PROVIDERS = {
    "local": (GROQ_MODEL, groq),
    "cloud": (CLOUD_MODEL, cloud),
}

# CLI flag -> which providers to run.
SELECTIONS = {
    "--both": ["local", "cloud"],
    "--local": ["local"],
    "--cloud": ["cloud"],
}


async def judge(prompt: str, outputs: dict[str, str]) -> str:
    listing = "\n\n".join(f"{label.upper()}:\n{out}" for label, out in outputs.items())
    msg = await _anthropic().messages.create(
        model=CLOUD_MODEL, max_tokens=1024, thinking={"type": "adaptive"},
        messages=[{"role": "user", "content":
            "Compare these answers to the same prompt. Say which is best and why in 2 sentences, "
            f"starting with 'WINNER: {'|'.join(outputs)}'.\n\n"
            f"PROMPT:\n{prompt}\n\n{listing}"}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


async def run_one(prompt: str, labels: list[str], do_judge: bool) -> dict:
    t = time.perf_counter()
    results = await asyncio.gather(*(PROVIDERS[l][1](prompt) for l in labels))  # all at once
    outputs = dict(zip(labels, results))
    record = {
        "prompt": prompt,
        "outputs": {l: {"model": PROVIDERS[l][0], "output": out} for l, out in outputs.items()},
        "elapsed_s": round(time.perf_counter() - t, 2),
    }
    if do_judge and len(outputs) >= 2:  # judging a single answer is pointless
        record["judgement"] = await judge(prompt, outputs)
    return record


async def main() -> None:
    argv = sys.argv[1:]
    labels = SELECTIONS[next((a for a in argv if a in SELECTIONS), "--both")]
    do_judge = "--judge" in argv
    rest = [a for a in argv if a not in SELECTIONS and a != "--judge"]

    if len(rest) == 1 and os.path.isfile(rest[0]):
        prompts = [ln.strip() for ln in open(rest[0]) if ln.strip()]
    else:
        prompts = rest
    if not prompts:
        sys.exit('Usage: python loop.py [--both|--local|--cloud] [--judge] "prompt" [...] | prompts.txt')

    with open("results.jsonl", "w") as f:
        for rec in await asyncio.gather(*(run_one(p, labels, do_judge) for p in prompts)):
            f.write(json.dumps(rec) + "\n")
            tag = f" -> {rec['judgement'].splitlines()[0]}" if "judgement" in rec else ""
            print(f"[{rec['elapsed_s']}s] {rec['prompt'][:50]!r}{tag}")
    print(f"\nWrote {len(prompts)} record(s) [{'+'.join(labels)}] -> results.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
