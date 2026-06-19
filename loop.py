"""Send each prompt to both backends at once, pair the input with both outputs,
and append it to results.jsonl for evaluation.

    export ANTHROPIC_API_KEY=sk-ant-...  GROQ_API_KEY=gsk_...
    python loop.py "your prompt" "another prompt"     # or: python loop.py prompts.txt
    python loop.py --judge "your prompt"              # also run a Claude-as-judge pass
"""

import asyncio
import json
import os
import sys
import time

from anthropic import AsyncAnthropic
from groq import AsyncGroq

CLOUD_MODEL = os.getenv("CLOUD_MODEL", "claude-opus-4-8")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))

anthropic = AsyncAnthropic()  # reads ANTHROPIC_API_KEY
groq_client = AsyncGroq()     # reads GROQ_API_KEY


async def groq(prompt: str) -> str:
    resp = await groq_client.chat.completions.create(
        model=GROQ_MODEL, max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


async def cloud(prompt: str) -> str:
    # Streamed so long outputs don't hit HTTP timeouts.
    async with anthropic.messages.stream(
        model=CLOUD_MODEL, max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = await stream.get_final_message()
    return "".join(b.text for b in msg.content if b.type == "text")


# label -> (model id, generator). Groq (open model) is the main backend; Claude is the cloud reference.
PROVIDERS = {
    "groq": (GROQ_MODEL, groq),
    "cloud": (CLOUD_MODEL, cloud),
}


async def judge(prompt: str, outputs: dict[str, str]) -> str:
    listing = "\n\n".join(f"{label.upper()}:\n{out}" for label, out in outputs.items())
    msg = await anthropic.messages.create(
        model=CLOUD_MODEL, max_tokens=1024, thinking={"type": "adaptive"},
        messages=[{"role": "user", "content":
            "Compare these answers to the same prompt. Say which is best and why in 2 sentences, "
            f"starting with 'WINNER: {'|'.join(outputs)}'.\n\n"
            f"PROMPT:\n{prompt}\n\n{listing}"}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


async def run_one(prompt: str, do_judge: bool) -> dict:
    t = time.perf_counter()
    labels = list(PROVIDERS)
    results = await asyncio.gather(*(fn(prompt) for _, fn in PROVIDERS.values()))  # all at once
    outputs = dict(zip(labels, results))
    record = {
        "prompt": prompt,
        "outputs": {label: {"model": PROVIDERS[label][0], "output": out}
                    for label, out in outputs.items()},
        "elapsed_s": round(time.perf_counter() - t, 2),
    }
    if do_judge:
        record["judgement"] = await judge(prompt, outputs)
    return record


async def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--judge"]
    do_judge = "--judge" in sys.argv
    if len(args) == 1 and os.path.isfile(args[0]):
        prompts = [ln.strip() for ln in open(args[0]) if ln.strip()]
    else:
        prompts = args
    if not prompts:
        sys.exit("Usage: python loop.py [--judge] \"prompt\" [\"prompt\" ...] | prompts.txt")

    with open("results.jsonl", "w") as f:
        for rec in await asyncio.gather(*(run_one(p, do_judge) for p in prompts)):
            f.write(json.dumps(rec) + "\n")
            tag = f" -> {rec['judgement'].splitlines()[0]}" if do_judge else ""
            print(f"[{rec['elapsed_s']}s] {rec['prompt'][:50]!r}{tag}")
    print(f"\nWrote {len(prompts)} paired records -> results.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
