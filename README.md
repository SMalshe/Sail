# Model Comparison Loop

Sends each prompt to one or both model backends, then pairs the input with the
output(s) so they can be evaluated side by side. Backends:

- **local** — Llama 70B via Groq (fast hosted inference; the main open-model backend)
- **cloud** — Claude via the Anthropic API

```
              ┌─▶ local  (Groq, Llama 70B)    ─▶ output ─┐
   prompt ────┤                                          ├─▶ {prompt, outputs} ─▶ results.jsonl
              └─▶ cloud  (Anthropic, Claude)  ─▶ output ─┘
                                                              └─(--judge)─▶ Claude ranks them
```

## Setup

```bash
cp .env.example .env     # then fill in GROQ_API_KEY and ANTHROPIC_API_KEY
```

`run.sh` creates the venv and installs deps on first run, so there's nothing else to do.

## Usage

```bash
./run.sh "Explain hash maps in 3 sentences"   # both backends (default)
./run.sh --local "..."                         # Groq (Llama) only
./run.sh --cloud prompts.txt                   # Claude only; one prompt per line
./run.sh --both --judge prompts.txt            # both, then have Claude rank them
```

`--local` only needs `GROQ_API_KEY`; `--cloud` only needs `ANTHROPIC_API_KEY` (clients
are built lazily). `--judge` is a no-op unless both backends ran. Output goes to
`results.jsonl`, one record per prompt:

```json
{
  "prompt": "Explain hash maps in 3 sentences",
  "outputs": {
    "local": {"model": "llama-3.3-70b-versatile", "output": "..."},
    "cloud": {"model": "claude-opus-4-8",          "output": "..."}
  },
  "elapsed_s": 2.1,
  "judgement": "WINNER: cloud. ..."        // only with --judge + both
}
```

## How it works

`loop.py` is the core:

- `groq()` / `cloud()` — each takes a prompt, returns the model's text.
- `PROVIDERS` — a `label -> (model, function)` registry; `SELECTIONS` maps the CLI flag to which labels run.
- `run_one()` — fires the selected providers at the same prompt concurrently (`asyncio.gather`) and pairs the input with the outputs.
- `--judge` — Claude reads the answers and picks the best (the "eval results" step).

## Config (env vars, set in `.env`)

| Var | Default | Notes |
|-----|---------|-------|
| `GROQ_API_KEY` | — | required for the local backend |
| `ANTHROPIC_API_KEY` | — | required for the cloud backend / judge |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | any model Groq serves |
| `CLOUD_MODEL` | `claude-opus-4-8` | e.g. `claude-haiku-4-5` for cheaper runs |
| `MAX_TOKENS` | `4096` | output cap |
