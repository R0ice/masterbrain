# masterbrain

A small, **parallel-fanout LLM router** that calls up to 12 model providers at once, scores their responses, and returns a synthesized best answer. All providers are free-tier by default.

Built for a 24/7 autonomous build loop where one provider going down can't take the pipeline with it.

## What it does

- Routes a single prompt across **Groq, Cerebras, Mistral, Gemini (with key rotation), OpenRouter, HuggingFace, Cohere, NVIDIA, Cloudflare Workers AI, AI21**, and Anthropic.
- **Tournament synthesis** — runs N providers in parallel, ranks responses, returns the synthesized winner.
- **Provider health tracking** — auto-disables providers on auth failure with a 30-min cooldown; a `DISABLED_PROVIDERS` env var permanently parks bad keys.
- **Gemini key rotation** — cycles through `GEMINI_API_KEY`, `GEMINI_API_KEY2`, `GEMINI_API_KEY3`, `GEMINI_API_KEY4` to dodge per-key quota limits.

## Usage

```bash
cp .env.example .env
# fill in whichever provider keys you have — missing ones are silently skipped
npm install   # no deps; this is just to create node_modules/ for tooling
node masterbrain.js "your prompt here"
```

Or import as a module:

```js
const { callMasterbrain } = require('./masterbrain.js');
const answer = await callMasterbrain('explain prompt caching in two sentences');
```

## Configuration

| Env var | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq (DeepSeek, Llama, Mixtral) |
| `CEREBRAS_API_KEY` | Cerebras Inference |
| `MISTRAL_API_KEY` | Mistral La Plateforme |
| `GEMINI_API_KEY` (`...2/3/4`) | Google AI Studio — rotate keys to dodge per-key quotas |
| `OPENROUTER_API_KEY` | OpenRouter |
| `HUGGINGFACE_API_KEY` | HuggingFace Inference |
| `COHERE_API_KEY` | Cohere |
| `NVIDIA_API_KEY` | NVIDIA NIM |
| `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | Cloudflare Workers AI |
| `AI21_API_KEY` | AI21 |
| `DISABLED_PROVIDERS` | Comma-list of providers to permanently skip (default: `cerebras,ai21,huggingface`) |

## Architecture

```
prompt → fanout(N providers, parallel) → score → synthesize → answer
                              │
                              └─ on auth failure: markProviderDead(30min cooldown)
```

- Failed providers stay dead for 30 min, then get one re-probe.
- The synthesize step itself runs through the same router, so it's tolerant of any single provider being down.

## Status

Production code, lifted from an autonomous build loop I run 24/7. Light cleanup for public release — no breaking changes from the version that actually ships.

## Author

[Seth Rice](https://r0ice.com/portfolio) — backend engineer, Elkhart, IN.
