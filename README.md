# Model Comparison Loop

Sends each prompt to two model backends **at the same time**, then pairs the input
with both outputs so they can be evaluated side by side. Backends:

- **groq** — Llama 70B via Groq (fast hosted inference; the main open-model backend)
- **cloud** — Claude via the Anthropic API

```
              ┌─▶ groq   (Groq, Llama 70B)    ─▶ output ─┐
   prompt ────┤                                          ├─▶ {prompt, outputs} ─▶ results.jsonl
              └─▶ cloud  (Anthropic, Claude)  ─▶ output ─┘
                                                              └─(--judge)─▶ Claude ranks them
```

## How it works

`loop.py` is the whole thing:

- `groq()` / `cloud()` — each takes a prompt, returns the model's text.
- `PROVIDERS` — a `label -> (model, function)` registry. Add or remove a line to change the lineup.
- `run_one()` — fires every provider at the same prompt concurrently (`asyncio.gather`) and pairs the input with all outputs.
- `main()` — runs every prompt, appends one JSON record per prompt to `results.jsonl`.
- `--judge` — optional pass where Claude reads each set of answers and picks the best (the "eval results" step).

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
export GROQ_API_KEY=gsk_...
```

## Usage

```bash
python loop.py "Explain hash maps in 3 sentences"   # prompts as args
python loop.py prompts.txt                           # or one prompt per line in a file
python loop.py --judge prompts.txt                   # also rank the answers
```

Output goes to `results.jsonl`, one record per prompt:

```json
{
  "prompt": "Explain hash maps in 3 sentences",
  "outputs": {
    "groq":  {"model": "llama-3.3-70b-versatile",  "output": "..."},
    "cloud": {"model": "claude-opus-4-8",          "output": "..."}
  },
  "elapsed_s": 2.1,
  "judgement": "WINNER: cloud. ..."        // only with --judge
}
```

## Config (env vars)

| Var | Default | Notes |
|-----|---------|-------|
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | any model Groq serves |
| `CLOUD_MODEL` | `claude-opus-4-8` | e.g. `claude-haiku-4-5` for cheaper runs |
| `MAX_TOKENS` | `4096` | output cap |

Want a local backend too? Add an Ollama function and one `PROVIDERS` line — the loop
fans out to whatever's registered. Claude's extended thinking is off for the head-to-head
so the generation step is fair; the `--judge` pass turns it on since judging benefits from it.
