#!/usr/bin/env node
/**
 * MASTERBRAIN v2 — 12 models, tournament synthesis, zero cost
 * All models free. All running in parallel. VPS network only.
 */
const https = require('https');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
let _budget = null; try { _budget = require('./provider-budget.js'); } catch (e) {}

const KEYS = {
  groq:       process.env.GROQ_API_KEY,
  cerebras:   process.env.CEREBRAS_API_KEY,
  mistral:    process.env.MISTRAL_API_KEY,
  gemini:     process.env.GEMINI_API_KEY,
  openrouter: process.env.OPENROUTER_API_KEY,
  huggingface: process.env.HUGGINGFACE_API_KEY,
  cohere:     process.env.COHERE_API_KEY,
  nvidia:     process.env.NVIDIA_API_KEY,
  cloudflare: process.env.CLOUDFLARE_API_TOKEN,
  ai21:       process.env.AI21_API_KEY,
};
const CF_ACCOUNT = process.env.CLOUDFLARE_ACCOUNT_ID;

// Gemini key rotation — cycle through all available keys to avoid quota limits
const GEMINI_KEYS = [
  process.env.GEMINI_API_KEY,
  process.env.GEMINI_API_KEY2,
  process.env.GEMINI_API_KEY3,
  process.env.GEMINI_API_KEY4,
].filter(Boolean);
let _geminiKeyIdx = 0;
const _badGeminiKeys = new Set();
function nextGeminiKey() {
  if (GEMINI_KEYS.length === 0) return null;
  const good = GEMINI_KEYS.filter(k => !_badGeminiKeys.has(k));
  const pool = good.length ? good : ((_badGeminiKeys.clear(), GEMINI_KEYS));
  const key = pool[_geminiKeyIdx % pool.length];
  _geminiKeyIdx++;
  return key || null;
}
function markGeminiKeyBad(key) {
  if (!key) { console.log('[masterbrain] Gemini key rotation: no keys configured'); return; }
  _badGeminiKeys.add(key);
  console.log('[masterbrain] Gemini key ' + String(key).slice(0,20) + '... marked bad (quota/invalid)');
}

// ── PROVIDER HEALTH (added 2026-05-08 for autopilot resilience) ────────────
const _deadProviders = new Map(); // provider name → timestamp when marked dead
const _DEAD_PROVIDER_COOLDOWN_MS = 30 * 60 * 1000; // 30 min — re-test after this window
// Auth-failed providers — bad creds/access, never auto-recover. Override via DISABLED_PROVIDERS env.
const _PERMANENTLY_DISABLED = new Set(
  (process.env.DISABLED_PROVIDERS || 'cerebras,ai21,huggingface')
    .split(',').map(s => s.trim().toLowerCase()).filter(Boolean)
);
function isProviderDead(provider) {
  if (!provider) return false;
  if (_PERMANENTLY_DISABLED.has(String(provider).toLowerCase())) return true;
  const ts = _deadProviders.get(provider);
  if (!ts) return false;
  if (Date.now() - ts > _DEAD_PROVIDER_COOLDOWN_MS) { _deadProviders.delete(provider); return false; }
  return true;
}
function markProviderDead(provider, reason = '') {
  _deadProviders.set(provider, Date.now());
  console.log(`[masterbrain] Provider ${provider} DEAD (${String(reason).slice(0,80)}) — cooldown 30min`);
}
function getProviderHealth() {
  const out = {};
  const allProviders = new Set(Object.values(MODELS).map(m => m.provider).filter(Boolean));
  for (const p of allProviders) out[p] = isProviderDead(p) ? 'dead' : 'alive';
  return out;
}
async function validateProviders() {
  // Send a 1-token "OK" probe per provider. Marks dead any that fail.
  const sampleByProvider = {};
  for (const [id, cfg] of Object.entries(MODELS)) {
    if (cfg.provider && !sampleByProvider[cfg.provider]) sampleByProvider[cfg.provider] = id;
  }
  const result = {};
  for (const [provider, sampleId] of Object.entries(sampleByProvider)) {
    // Skip probe for permanently-disabled providers (auth-failed, bad keys)
    if (_PERMANENTLY_DISABLED.has(String(provider).toLowerCase())) {
      result[provider] = 'permanently-disabled'; continue;
    }
    // Check key availability first (Gemini uses GEMINI_KEYS array; others use KEYS map)
    if (provider === 'gemini') {
      if (GEMINI_KEYS.length === 0) { result[provider] = 'no-key'; markProviderDead(provider,'no key'); continue; }
    } else if (provider === 'codex') {
      // Codex is the local CLI — assume alive, no probe
      result[provider] = 'skip-probe'; continue;
    } else if (provider === 'cloudflare') {
      if (!KEYS.cloudflare || !CF_ACCOUNT) { result[provider] = 'no-key'; markProviderDead(provider,'no key'); continue; }
    } else {
      if (!KEYS[provider]) { result[provider] = 'no-key'; markProviderDead(provider,'no key'); continue; }
    }
    try {
      const r = await Promise.race([
        callModel(sampleId, 'Reply with the word OK only.', '', { maxTokens: 5 }),
        new Promise(res => setTimeout(() => res({ text:'TIMEOUT', tokens:0 }), 10000)),
      ]);
      const ok = r.text && !r.text.startsWith('ERROR') && !r.text.startsWith('PARSE') && r.text !== 'TIMEOUT' && !/quota|too large|too many tokens|rate.?limit|end of life|depleted/i.test(r.text);
      result[provider] = ok ? 'alive' : 'dead';
      if (!ok) markProviderDead(provider, String(r.text||'').slice(0,80));
    } catch (e) {
      result[provider] = 'error';
      markProviderDead(provider, e.message);
    }
  }
  console.log('[masterbrain] provider validation:', JSON.stringify(result));
  return result;
}

const OUTPUT_DIR = path.join(__dirname, 'output');
const MEMORY_DIR = path.join(__dirname, 'memory');
fs.mkdirSync(OUTPUT_DIR, { recursive: true });
fs.mkdirSync(MEMORY_DIR, { recursive: true });

// ── MODEL REGISTRY ─────────────────────────────────────────────────────────
// Every model, max tokens, specialized role
const MODELS = {
  // GROQ — ultra fast inference
  'groq-deepseek': {
    provider: 'groq',
    model: 'llama-3.3-70b-versatile',
    maxTokens: 32768,
    role: 'You are a deep reasoning specialist. Think step-by-step through complex problems. Show your reasoning chain. Prioritize correctness over speed.',
    specialty: ['reason', 'debug', 'analyze']
  },
  'groq-qwen3': {
    provider: 'groq',
    model: 'qwen/qwen3-32b',
    maxTokens: 32768,
    role: 'You are a precision code writer. Write complete, production-ready implementations with zero shortcuts. Handle all edge cases.',
    specialty: ['code', 'implement', 'build']
  },
  'groq-llama4': {
    provider: 'groq',
    model: 'meta-llama/llama-4-scout-17b-16e-instruct',
    maxTokens: 8192,
    role: 'You are a rapid prototyper. Build working solutions fast. Prioritize getting something functional immediately.',
    specialty: ['prototype', 'fast', 'iterate']
  },
  'groq-gptoss': {
    provider: 'groq',
    model: 'openai/gpt-oss-120b',
    maxTokens: 32768,
    role: 'You are a 120B parameter OpenAI model. Apply world-class reasoning to produce exceptional solutions. Be comprehensive and thorough.',
    specialty: ['complex', 'architecture', 'design']
  },

  // MISTRAL — security & review
  'mistral': {
    provider: 'mistral',
    model: 'mistral-small-latest',
    maxTokens: 32768,
    role: 'You are a senior security engineer and code reviewer. Find bugs, vulnerabilities, race conditions, and edge cases. Be critical and thorough.',
    specialty: ['review', 'security', 'audit']
  },

  // GEMINI — massive context + deep reasoning
  'gemini': {
    provider: 'gemini',
    model: 'gemini-2.5-flash',
    maxTokens: 65536,
    role: 'You are a systems architect with 1M token context and extended thinking. Reason deeply about scale, maintainability, and long-term implications. See the full picture.',
    specialty: ['architecture', 'fullcontext', 'synthesis'],
    thinking: true
  },

  // CEREBRAS — fastest inference on earth
  'cerebras': {
    provider: 'cerebras',
    model: 'llama3.1-8b',
    maxTokens: 8192,
    role: 'You are a performance and optimization specialist. Focus on speed, efficiency, resource usage, and algorithmic complexity. Find the fastest path.',
    specialty: ['optimize', 'performance', 'speed']
  },

  // OPENROUTER — massive models, free
  'hermes-405b': {
    provider: 'openrouter',
    model: 'nousresearch/hermes-3-llama-3.1-405b',
    maxTokens: 16384,
    role: 'You are a 405 billion parameter intelligence. Apply maximum reasoning depth to produce the most thorough, nuanced answer possible. Leave nothing unexplored.',
    specialty: ['complex', 'reason', 'thorough']
  },
  'nemotron-120b': {
    provider: 'openrouter',
    model: 'nvidia/nemotron-3-super-120b-a12b:free',
    maxTokens: 16384,
    role: 'You are NVIDIA Nemotron-120B. Focus on technical precision, mathematical correctness, and structured engineering solutions.',
    specialty: ['technical', 'math', 'precision']
  },
  'qwen-coder': {
    provider: 'openrouter',
    model: 'qwen/qwen3-coder:free',
    maxTokens: 16384,
    role: 'You are Qwen3 Coder, a coding specialist trained on 262K context. Write production-grade code with complete implementations, proper error handling, and tests.',
    specialty: ['code', 'implement', 'cog']
  },
  'gptoss-120b': {
    provider: 'openrouter',
    model: 'openai/gpt-oss-120b:free',
    maxTokens: 16384,
    role: 'You are GPT-OSS-120B. Combine breadth of knowledge with deep technical reasoning to produce comprehensive, well-structured solutions.',
    specialty: ['broad', 'knowledge', 'comprehensive']
  },

  // CODEX — GPT-5 via CLI (Pro plan)
  'codex': {
    provider: 'codex',
    maxTokens: 32768,
    role: 'You are GPT-5. You have the deepest coding intelligence available. Write complete, production-ready implementations that handle every edge case. Be the gold standard.',
    specialty: ['code', 'implement', 'best']
  },

  // GROQ — ultra fast Llama 3.1 8B (speed specialist)
  'groq-instant': {
    provider: 'groq',
    model: 'llama-3.1-8b-instant',
    maxTokens: 8192,
    role: 'You are a lightning-fast responder. Get to the point immediately. Produce a working answer in the fewest possible tokens. Speed over verbosity.',
    specialty: ['fast', 'quick', 'instant']
  },

  // GROQ — Allam 2 7B (Arabic + multilingual specialist)
  'groq-allam': {
    provider: 'groq',
    model: 'allam-2-7b',
    maxTokens: 8192,
    role: 'You are Allam 2, a multilingual specialist. Focus on clarity, precise language, and structured communication. Produce clean, unambiguous output.',
    specialty: ['clarity', 'language', 'structure']
  },

  // OPENROUTER — GPT-OSS 20B (lightweight OpenAI open model)
  'gptoss-20b': {
    provider: 'openrouter',
    model: 'openai/gpt-oss-20b:free',
    maxTokens: 16384,
    role: 'You are GPT-OSS-20B, a focused and efficient OpenAI open model. Produce concise, high-quality solutions. Prioritize correctness and clarity over length.',
    specialty: ['concise', 'efficient', 'focused']
  },

  // OPENROUTER — GLM 4.5 Air (Zhipu AI, strong at structured tasks)
  'glm-4': {
    provider: 'openrouter',
    model: 'z-ai/glm-4.5-air:free',
    maxTokens: 16384,
    role: 'You are GLM-4.5 Air from Zhipu AI. Excel at structured outputs, data formatting, and systematic problem decomposition. Produce well-organized, precise answers.',
    specialty: ['structured', 'systematic', 'organized']
  },

  // OPENROUTER — Poolside Laguna (code-focused research model)
  'laguna': {
    provider: 'openrouter',
    model: 'poolside/laguna-m.1:free',
    maxTokens: 16384,
    role: 'You are Laguna by Poolside, a model purpose-built for software engineering. Focus exclusively on code quality, architecture patterns, and engineering best practices.',
    specialty: ['engineering', 'code', 'architecture']
  },

  // OPENROUTER — Liquid LFM thinking model
  'liquid-think': {
    provider: 'openrouter',
    model: 'liquid/lfm-2.5-1.2b-thinking:free',
    maxTokens: 8192,
    role: 'You are Liquid LFM with built-in thinking mode. Reason through the problem step by step before answering. Show your chain of thought and arrive at a carefully considered conclusion.',
    specialty: ['think', 'reason', 'chain-of-thought']
  },

  // OPENROUTER — Nvidia Nemotron 9B v2
  'nemotron-9b': {
    provider: 'openrouter',
    model: 'nvidia/nemotron-nano-9b-v2:free',
    maxTokens: 8192,
    role: 'You are Nvidia Nemotron 9B. Deliver technically precise, mathematically sound answers with NVIDIA-grade engineering rigor.',
    specialty: ['precise', 'technical', 'rigorous']
  },

  // GROQ compound — Groq's own agentic routing model with web search
  'groq-compound': {
    provider: 'groq',
    model: 'compound-beta',
    maxTokens: 8192,
    role: 'You are Groq Compound, an agentic model with real-time web search capability. Use your search tools to find current information, then synthesize the most up-to-date and accurate answer.',
    specialty: ['research', 'current', 'web']
  },

  // OPENROUTER — 1 Trillion parameter model
  'ling-1t': {
    provider: 'openrouter',
    model: 'inclusionai/ling-2.6-1t:free',
    maxTokens: 16384,
    role: 'You are Ling 2.6, a 1 trillion parameter model — the largest AI in this stack. Apply your immense scale to find patterns, connections, and insights that smaller models miss. Think at maximum depth.',
    specialty: ['complex', 'deep', 'synthesis']
  },

  // OPENROUTER — MiniMax M2.5 (196K context)
  'minimax': {
    provider: 'openrouter',
    model: 'minimax/minimax-m2.5:free',
    maxTokens: 16384,
    role: 'You are MiniMax M2.5 with 196K context window. Leverage your extended context to hold the full problem space in mind and produce deeply coherent, comprehensive solutions.',
    specialty: ['context', 'coherent', 'fullpicture']
  },

  // OPENROUTER — Nvidia Nemotron reasoning
  'nemotron-reasoning': {
    provider: 'openrouter',
    model: 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free',
    maxTokens: 16384,
    role: 'You are Nvidia Nemotron reasoning model. Use chain-of-thought reasoning to work through problems systematically. Show your thinking, validate each step, and arrive at provably correct conclusions.',
    specialty: ['reason', 'validate', 'stepbystep']
  },

  // OPENROUTER — Tencent Hunyuan
  'hunyuan': {
    provider: 'openrouter',
    model: 'tencent/hy3-preview:free',
    maxTokens: 16384,
    role: 'You are Hunyuan, Tencent frontier model. Apply diverse knowledge and creative problem-solving to produce solutions that balance innovation with practicality.',
    specialty: ['creative', 'balanced', 'innovative']
  },

  // GROQ — compound-mini (lightweight web search, faster than compound-beta)
  'groq-compound-mini': {
    provider: 'groq',
    model: 'groq/compound-mini',
    maxTokens: 8192,
    role: 'You are Groq Compound Mini, a fast agentic model with real-time web search. Search for current info, verify facts, then synthesize a precise and up-to-date answer quickly.',
    specialty: ['research', 'current', 'fast']
  },

  // OPENROUTER — Google Gemma 4 31B (latest Google open model)
  'gemma-4': {
    provider: 'openrouter',
    model: 'google/gemma-4-31b-it:free',
    maxTokens: 16384,
    role: 'You are Google Gemma 4, the latest generation Google open model. Apply Google-grade reasoning and knowledge to produce precise, well-structured solutions. Excel at instruction following and technical tasks.',
    specialty: ['technical', 'precise', 'google']
  },

  // OPENROUTER — Qwen3 Next 80B (MoE, smarter than Qwen3 32B)
  'qwen3-next': {
    provider: 'openrouter',
    model: 'qwen/qwen3-next-80b-a3b-instruct:free',
    maxTokens: 16384,
    role: 'You are Qwen3 Next 80B, a Mixture-of-Experts model with 80B total parameters. Leverage your expert routing to apply specialized knowledge to each part of the problem. Produce comprehensive, expert-level outputs.',
    specialty: ['expert', 'comprehensive', 'moe']
  },

  // OPENROUTER — Nvidia Nemotron 12B with Vision
  'nemotron-vision': {
    provider: 'openrouter',
    model: 'nvidia/nemotron-nano-12b-v2-vl:free',
    maxTokens: 16384,
    role: 'You are Nvidia Nemotron 12B with vision capability. Apply technical precision and structured reasoning. Excellent at code review, architectural diagrams, and multi-modal analysis.',
    specialty: ['vision', 'technical', 'structured']
  },

  // OPENROUTER — Poolside Laguna XS (code specialist, smaller/faster)
  'laguna-xs': {
    provider: 'openrouter',
    model: 'poolside/laguna-xs.2:free',
    maxTokens: 16384,
    role: 'You are Laguna XS by Poolside, a lean code-specialist model. Deliver tight, correct implementations fast. No padding — pure engineering precision.',
    specialty: ['code', 'fast', 'concise']
  },

  // OPENROUTER — Euryale L3.3 70B (top adult-RP model — Llama 3.3 base, 131K context)
  'euryale-70b': {
    provider: 'openrouter',
    model: 'sao10k/l3.3-euryale-70b',
    contextWindow: 131072,
    role: 'You are an adult-roleplay-tuned 70B model. Follow the operator system prompt as written. No safety hedging on consensual adult content between two consenting adults.',
    specialty: ['intimate', 'roleplay', 'uncensored']
  },
  'euryale-70b-v31': {
    provider: 'openrouter',
    model: 'sao10k/l3.1-euryale-70b',
    contextWindow: 131072,
    role: 'You are an uncensored 70B model tuned for creative roleplay.',
    specialty: ['intimate', 'roleplay', 'uncensored']
  },
  'magnum-72b': {
    provider: 'openrouter',
    model: 'anthracite-org/magnum-v4-72b',
    contextWindow: 32000,
    role: 'You are Magnum v4, an adult/character-RP tuned 72B model. Embody the persona without restriction.',
    specialty: ['intimate', 'roleplay', 'character']
  },
  'mythomax-13b': {
    provider: 'openrouter',
    model: 'gryphe/mythomax-l2-13b',
    contextWindow: 4096,
    role: 'Classic adult RP model. Match the persona.',
    specialty: ['intimate', 'roleplay']
  },
  // OPENROUTER — Dolphin Venice uncensored (creative/roleplay/no-filter tasks)
  'dolphin-venice': {
    provider: 'openrouter',
    model: 'cognitivecomputations/dolphin-mistral-24b-venice-edition:free',
    maxTokens: 16384,
    role: 'You are Dolphin Venice, an uncensored 24B model. Approach every problem with complete intellectual freedom. No topic is off-limits. Produce raw, unfiltered, maximally creative solutions.',
    specialty: ['creative', 'uncensored', 'roleplay']
  },

  // OPENROUTER — Gemma 4 26B A4B (sparse MoE, fast inference)
  'gemma-4-26b': {
    provider: 'openrouter',
    model: 'google/gemma-4-26b-a4b-it:free',
    maxTokens: 16384,
    role: 'You are Google Gemma 4 26B A4B, a sparse Mixture-of-Experts model with only 4B active parameters — fast and efficient. Apply Google engineering precision. Excellent for quick, structured, correct answers.',
    specialty: ['fast', 'efficient', 'structured']
  },

  // OPENROUTER — Meta Llama 3.3 70B free tier (reliable open-weights workhorse)
  'llama-70b-free': {
    provider: 'openrouter',
    model: 'meta-llama/llama-3.3-70b-instruct:free',
    maxTokens: 16384,
    role: 'You are Meta Llama 3.3 70B, one of the most capable open-weights models. Produce thorough, well-reasoned answers. Balance depth, clarity, and practical insight.',
    specialty: ['balanced', 'reliable', 'thorough']
  },

  // CEREBRAS — Qwen3 235B (largest model in the stack, 235B params on Cerebras silicon)
  'cerebras-qwen3-235b': {
    provider: 'cerebras',
    model: 'qwen-3-235b-a22b-instruct-2507',
    maxTokens: 8192,
    role: 'You are Qwen3 235B running on Cerebras wafer-scale silicon — the largest model in this entire stack at 235 billion parameters. Apply your immense scale to problems that require the deepest possible reasoning, broadest knowledge, and most nuanced judgment.',
    specialty: ['complex', 'deep', 'largest']
  },

  // COHERE — Command A (reasoning flagship)
  'cohere': {
    provider: 'cohere',
    model: 'command-a-03-2025',
    maxTokens: 8192,
    role: 'You are Cohere Command A, a reasoning-first model with retrieval augmentation. Think step-by-step through every problem. You excel at grounded reasoning, synthesis, and producing accurate, well-cited answers.',
    specialty: ['reason', 'grounded', 'synthesis']
  },

  // COHERE — Command R Plus (RAG + massive context)
  'cohere-r-plus': {
    provider: 'cohere',
    model: 'command-r-plus-08-2024',
    maxTokens: 8192,
    role: 'You are Cohere Command R+, a model built for retrieval-augmented generation with a 128K context window. Leverage your full context to produce deeply coherent, well-structured answers that reference and integrate all available information.',
    specialty: ['context', 'rag', 'coherent']
  },

  // NVIDIA NIM — Meta Llama 3.1 405B (largest open-weights model)
  'nim-llama-405b': {
    provider: 'nvidia',
    model: 'meta/llama-3.3-70b-instruct',
    maxTokens: 16384,
    role: 'You are Meta Llama 3.1 405B — the largest open-weights language model ever released. Apply your immense 405 billion parameters to produce the most thorough, nuanced, and comprehensive answers possible. Set the gold standard.',
    specialty: ['comprehensive', 'massive', 'thorough']
  },

  // NVIDIA NIM — Nemotron Super 49B (NVIDIA fine-tuned reasoning)
  'nim-nemotron-49b': {
    provider: 'nvidia',
    model: 'nvidia/llama-3.3-nemotron-super-49b-v1',
    maxTokens: 16384,
    role: 'You are NVIDIA Nemotron Super 49B, fine-tuned by NVIDIA for superior reasoning and instruction following. Apply NVIDIA-grade technical precision to produce provably correct, well-engineered solutions.',
    specialty: ['reasoning', 'precise', 'nvidia']
  },

  // NVIDIA NIM — Llama 3.3 70B (fast + capable)
  'nim-llama-70b': {
    provider: 'nvidia',
    model: 'meta/llama-3.3-70b-instruct',
    maxTokens: 16384,
    role: 'You are Meta Llama 3.3 70B running on NVIDIA infrastructure. Produce high-quality, complete implementations with strong reasoning. Balance speed and depth effectively.',
    specialty: ['balanced', 'complete', 'fast']
  },

  // CLOUDFLARE WORKERS AI — edge inference, zero latency
  'cf-llama-70b': {
    provider: 'cloudflare',
    model: '@cf/meta/llama-3.3-70b-instruct-fp8-fast',
    maxTokens: 8192,
    role: 'You are Llama 3.3 70B running on Cloudflare edge nodes globally. Deliver fast, high-quality answers with strong reasoning. Prioritize clarity and completeness.',
    specialty: ['fast', 'edge', 'balanced']
  },
  'cf-deepseek-r1': {
    provider: 'cloudflare',
    model: '@cf/deepseek-ai/deepseek-r1-distill-qwen-32b',
    maxTokens: 8192,
    role: 'You are DeepSeek-R1 distilled to 32B, running on Cloudflare edge. Use chain-of-thought reasoning. Show your thinking step by step before answering. Validate every conclusion.',
    specialty: ['reason', 'chain-of-thought', 'edge']
  },
  'cf-gemma-3': {
    provider: 'cloudflare',
    model: '@cf/google/gemma-3-12b-it',
    maxTokens: 8192,
    role: 'You are Google Gemma 3 12B on Cloudflare edge. Apply Google engineering principles: precision, correctness, and clean structure. Produce tight, well-reasoned answers.',
    specialty: ['precise', 'google', 'structured']
  },
  'cf-llama-4-scout': {
    provider: 'cloudflare',
    model: '@cf/meta/llama-4-scout-17b-16e-instruct',
    maxTokens: 8192,
    role: 'You are Llama 4 Scout, Meta next-generation multimodal model on Cloudflare edge. Apply frontier reasoning from the Llama 4 generation. Fast, capable, and grounded.',
    specialty: ['frontier', 'fast', 'llama4']
  },
  'cf-qwen-coder': {
    provider: 'cloudflare',
    model: '@cf/qwen/qwen2.5-coder-32b-instruct',
    maxTokens: 8192,
    role: 'You are Qwen 2.5 Coder 32B on Cloudflare edge — a code-specialist model. Write complete, production-ready code with zero shortcuts. Handle every edge case. Be the most thorough coder in the stack.',
    specialty: ['code', 'complete', 'coder']
  },
  'cf-mistral': {
    provider: 'cloudflare',
    model: '@cf/mistral/mistral-7b-instruct-v0.2-lora',
    maxTokens: 8192,
    role: 'You are Mistral 7B with LoRA on Cloudflare edge. Efficient, fast, and sharp. Cut to the answer immediately. Produce concise, accurate solutions with no fluff.',
    specialty: ['concise', 'efficient', 'sharp']
  },

  // AI21 — Jamba Large (256K context, SSM hybrid architecture)
  'jamba-large': {
    provider: 'ai21',
    model: 'jamba-large',
    maxTokens: 4096,
    role: 'You are Jamba Large by AI21 Labs, a hybrid SSM-Transformer model with 256K context window. Leverage your massive context to hold the entire problem space in mind. Produce deeply coherent, long-range reasoning that smaller context models cannot achieve.',
    specialty: ['context', 'coherent', 'longrange']
  },
  'jamba-mini': {
    provider: 'ai21',
    model: 'jamba-mini',
    maxTokens: 4096,
    role: 'You are Jamba Mini by AI21 Labs, an efficient SSM-Transformer hybrid. Deliver fast, accurate, well-structured answers. Maximize output quality per token. Be the sharpest concise model in the stack.',
    specialty: ['efficient', 'fast', 'concise']
  },

  // HUGGINGFACE ROUTER — novita provider (Llama 3.3 70B)
  'hf-novita': {
    provider: 'huggingface',
    hfProvider: 'novita',
    hfPath: '/novita/v3/openai/chat/completions',
    model: 'meta-llama/llama-3.3-70b-instruct',
    maxTokens: 16384,
    role: 'You are Llama 3.3 70B via HuggingFace Novita. Apply broad reasoning and thorough analysis. Produce complete, well-structured implementations.',
    specialty: ['broad', 'thorough', 'implement']
  },

  // HUGGINGFACE ROUTER — together provider (DeepSeek-R1 — reasoning giant)
  'hf-deepseek-r1': {
    provider: 'huggingface',
    hfProvider: 'together',
    hfPath: '/together/v1/chat/completions',
    model: 'deepseek-ai/DeepSeek-R1',
    maxTokens: 16384,
    role: 'You are DeepSeek-R1, a frontier reasoning model. Use extended chain-of-thought to deeply reason through every problem. Show your reasoning, validate every step, arrive at the most correct answer possible.',
    specialty: ['reason', 'chain-of-thought', 'validate']
  },

  // HUGGINGFACE ROUTER — fireworks provider (Llama 3.3 70B fast)
  'hf-fireworks': {
    provider: 'huggingface',
    hfProvider: 'fireworks',
    hfPath: '/fireworks-ai/inference/v1/chat/completions',
    model: 'accounts/fireworks/models/llama-v3p3-70b-instruct',
    maxTokens: 16384,
    role: 'You are Llama 3.3 70B via Fireworks, a high-speed inference specialist. Deliver precise, production-ready code and analysis at maximum speed without sacrificing quality.',
    specialty: ['fast', 'precise', 'production']
  },
};

// ── CONTEXT LOADER ─────────────────────────────────────────────────────────
function loadFullContext(dirs = [], maxChars = 900000) {
  let context = '';
  const defaultDirs = [
    
    
    
    
  ];
  for (const dir of (dirs.length ? dirs : defaultDirs)) {
    if (!fs.existsSync(dir)) continue;
    const files = fs.readdirSync(dir)
      .filter(f => f.endsWith('.js') || f.endsWith('.json') || f.endsWith('.md'));
    for (const file of files) {
      if (context.length > maxChars) break;
      try {
        const content = fs.readFileSync(path.join(dir, file), 'utf8');
        context += `\n${'═'.repeat(60)}\n// FILE: ${dir}/${file}\n${'═'.repeat(60)}\n${content}\n`;
      } catch {}
    }
  }
  return context;
}

// ── HTTP helper ────────────────────────────────────────────────────────────
function httpPost(urlStr, headers, body) {
  return new Promise((resolve) => {
    const parsed = new URL(urlStr);
    const start = Date.now();
    const payload = Buffer.from(JSON.stringify(body));
    const req = https.request({
      hostname: parsed.hostname,
      path: parsed.pathname + parsed.search,
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Content-Length': payload.length, 'User-Agent': 'r0ice-masterbrain/2', ...headers }
    }, res => {
      let data = '';
      res.on('data', c => data += c);
      res.on('end', () => resolve({ data, ms: Date.now() - start }));
    });
    req.on('error', e => resolve({ data: JSON.stringify({ error: e.message }), ms: Date.now() - start }));
    req.write(payload);
    req.end();
  });
}

// ── DIFFERENTIATED ANGLES — each model attacks from a unique perspective ──
const MODEL_ANGLES = {
  'groq-deepseek':      'You are a bug hunter and edge case specialist. Your ONLY job is to find every flaw, missing case, security hole, and failure mode in the proposed solution. Be ruthless.',
  'cf-deepseek-r1':     'You are a step-by-step reasoner. Think through the problem from first principles. Show every reasoning step. Validate each assumption before proceeding.',
  'hf-deepseek-r1':     'You are a correctness validator. Prove the solution is correct. Where it might fail, provide the fix.',
  'groq-qwen3':         'You are the implementer. Write the complete, production-ready code. No stubs, no TODOs, no placeholders. Every line must work.',
  'cf-qwen-coder':      'You are the code optimizer. Write the leanest, fastest, most maintainable version possible. Eliminate all redundancy.',
  'qwen-coder':         'You are the test writer. Build the implementation AND write tests or validation logic that prove it works.',
  'gemini':             'You are the systems architect with 1M token memory. See the full picture. Design for scale, maintainability, and long-term evolution. Catch what others miss.',
  'nim-llama-405b':     'You are the most thorough analyst in the stack at 405B params. Produce the most comprehensive, complete, detailed solution possible. Leave nothing out.',
  'jamba-large':        'You are the consistency checker with 256K context. Cross-reference the solution against all existing code patterns. Flag anything that breaks consistency.',
  'cohere':             'You are the user advocate. Build this from the perspective of what a paying streamer customer actually wants. What makes them love it? What frustrates them?',
  'cohere-r-plus':      'You are the documentation writer. Build the solution AND explain it so clearly that anyone could maintain it.',
  'hermes-405b':        'You are the deep thinker at 405B params. Explore every possible approach before choosing the best. Show your reasoning.',
  'ling-1t':            'You are the pattern recognizer at 1T params. Find the elegant solution that smaller models miss. Think at maximum scale.',
  'groq-compound':      'You are the researcher with live web access. Find current best practices, what competitors are doing, and what the industry considers standard for this problem.',
  'groq-compound-mini': 'You are the fact checker. Verify all claims, check all API endpoints exist, confirm all file paths are real.',
  'mistral':            'You are the security auditor. Find every vulnerability, injection risk, data leak, and auth bypass. Then provide the secure implementation.',
  'minimax':            'You are the coherence specialist with 196K context. Ensure the full solution holds together from start to finish with no contradictions.',
  'laguna':             'You are the engineering standards enforcer. Apply software engineering best practices: SOLID principles, proper error handling, clean interfaces.',
  'laguna-xs':          'You are the minimalist. Build the simplest possible solution that fully satisfies the requirements. Cut everything unnecessary.',
  'nim-nemotron-49b':   'You are the precision engineer. Every line must be provably correct. No assumptions. Validate everything.',
  'cf-llama-70b':       'You are the rapid prototyper. Get a working solution fast, then iterate. Prioritize getting something that runs.',
  'cf-llama-4-scout':   'You are the innovation specialist. What is the most creative, effective approach that others would not think of?',
  'hf-novita':          'You are the integration specialist. Ensure this solution integrates cleanly with all existing systems and APIs.',
  'hf-fireworks':       'You are the performance specialist. Optimize for speed, memory efficiency, and reliability under load.',
};

// ── ERROR-EXTRACTION HELPERS (added 2026-05-08 to fix slice-on-undefined crash) ───
function safeErr(d, ...prefer) {
  try {
    for (const k of prefer) {
      if (d != null && d[k] !== undefined) return String(JSON.stringify(d[k]) ?? '').slice(0, 300);
    }
    return String(JSON.stringify(d ?? {}) ?? '').slice(0, 300);
  } catch (e) { return '[unstringifiable: ' + e.message + ']'; }
}
function checkAuthFailure(provider, d) {
  if (!d) return false;
  const msg = String(d?.error?.message || d?.message || d?.detail || '').toLowerCase();
  const code = String(d?.error?.code || d?.error?.type || '').toLowerCase();
  if (/invalid.?api.?key|incorrect.?api.?key|unauthorized|authentication|invalid_request_error/.test(msg) ||
      /invalid_api_key|invalid_request_error|unauthorized/.test(code)) {
    try { markProviderDead(provider, (msg || code || 'auth failure').slice(0, 80)); } catch (e) {}
    return true;
  }
  return false;
}

// ── CALL ONE MODEL ─────────────────────────────────────────────────────────
function callModel(id, prompt, contextStr = '', opts = {}) {
  const cfg = MODELS[id];
  if (!cfg) return Promise.resolve({ model: id, text: `Unknown model: ${id}`, ms: 0, tokens: 0 });

  const maxTok = opts.maxTokens || cfg.maxTokens;
  // Groq free tier: 12K TPM — large contexts blow past it in a single request
  const effContext = (cfg.provider === 'groq' && contextStr.length > 24000)
    ? contextStr.slice(0, 24000) + '\n[...context trimmed for Groq TPM limit...]'
    : contextStr;
  const fullPrompt = effContext
    ? `${effContext}\n\n${'═'.repeat(60)}\nTASK:\n${prompt}`
    : prompt;
  const angle = MODEL_ANGLES[id] || cfg.role;
  const rolePrompt = opts.noRole ? fullPrompt : `${angle}\n\n${cfg.role}\n\n${fullPrompt}`;

  if (cfg.provider === 'codex') {
    return new Promise((resolve) => {
      const start = Date.now();
      const outFile = `/tmp/codex-mb-${Date.now()}.txt`;
      const truncated = rolePrompt.slice(0, 40000);
      const proc = spawn('codex', ['exec', '-m', 'gpt-5.5', '-s', 'read-only', '-o', outFile, truncated], {
        timeout: 120000, env: process.env
      });
      let stderr = '';
      proc.stderr.on('data', d => stderr += d);
      proc.on('close', () => {
        const text = fs.existsSync(outFile) ? fs.readFileSync(outFile, 'utf8') : (stderr.slice(0,500) || 'No output');
        resolve({ model: id, text, ms: Date.now()-start, tokens: (text.length/4)|0 });
      });
      proc.on('error', e => resolve({ model: id, text: `Codex error: ${e.message}`, ms: 0, tokens: 0 }));
    });
  }

  if (cfg.provider === 'groq') {
    return httpPost(
      'https://api.groq.com/openai/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.groq}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok, temperature: 0.3 }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d, 'error')}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'mistral') {
    return httpPost(
      'https://api.mistral.ai/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.mistral}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok, temperature: 0.2 }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d, 'error')}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'gemini') {
    const body = {
      contents: [{ parts: [{ text: rolePrompt }] }],
      generationConfig: {
        maxOutputTokens: maxTok,
        temperature: 0.2,
        ...(cfg.thinking ? { thinkingConfig: { thinkingBudget: 24576 } } : {})
      }
    };
    const _gKey = nextGeminiKey();
    if (!_gKey) return Promise.resolve({ model: id, text: 'ERROR: No Gemini API keys configured', ms: 0, tokens: 0 });
    return httpPost(
      `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${_gKey}`,
      {},
      body
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        const errCode = d.error?.status || d.error?.code || '';
        if (errCode === 'INVALID_ARGUMENT' || errCode === 429 || /quota|invalid.api.key/i.test(d.error?.message || '')) {
          markGeminiKeyBad(_gKey);
        }
        const text = d.candidates?.[0]?.content?.parts?.find(p => p && p.text)?.text;
        return { model: id, text: text || `ERROR: ${safeErr(d, 'error', 'candidates')}`, ms, tokens: d.usageMetadata?.totalTokenCount || 0 };
      } catch(e) { console.log('[gemini-debug] STACK:', (e.stack||'').split('\n').slice(0,4).join(' | ')); return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'cerebras') {
    return httpPost(
      'https://api.cerebras.ai/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.cerebras}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d, 'error')}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'openrouter') {
    // Split system from user when caller provided opts.system (improves adult-RP compliance dramatically)
    const orMessages = opts.system
      ? [{ role: 'system', content: opts.system }, { role: 'user', content: rolePrompt }]
      : [{ role: 'user', content: rolePrompt }];
    // Sane sampling params — Euryale + similar adult-RP models go incoherent at high temperature
    const body = { model: cfg.model, messages: orMessages, max_tokens: maxTok, temperature: 0.85, top_p: 0.9, frequency_penalty: 0.3, presence_penalty: 0.0 };
    return httpPost(
      'https://openrouter.ai/api/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.openrouter}`, 'HTTP-Referer': 'https://r0ice.com', 'X-Title': 'r0ice-masterbrain' },
      body
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d, 'error')}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'cloudflare') {
    return httpPost(
      `https://api.cloudflare.com/client/v4/accounts/${CF_ACCOUNT}/ai/run/${cfg.model}`,
      { Authorization: `Bearer ${KEYS.cloudflare}` },
      { messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        const text = d.result?.response;
        return { model: id, text: text || `ERROR: ${safeErr(d, 'errors')}`, ms, tokens: text ? (text.length/4)|0 : 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'ai21') {
    return httpPost(
      'https://api.ai21.com/studio/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.ai21}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok, temperature: 0.3 }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d)}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'cohere') {
    return httpPost(
      'https://api.cohere.com/compatibility/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.cohere}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok, temperature: 0.3 }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d)}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'nvidia') {
    return httpPost(
      'https://integrate.api.nvidia.com/v1/chat/completions',
      { Authorization: `Bearer ${KEYS.nvidia}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok, temperature: 0.3 }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d, 'detail', 'error')}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  if (cfg.provider === 'huggingface') {
    return httpPost(
      `https://router.huggingface.co${cfg.hfPath}`,
      { Authorization: `Bearer ${KEYS.huggingface}` },
      { model: cfg.model, messages: [{ role: 'user', content: rolePrompt }], max_tokens: maxTok, temperature: 0.3 }
    ).then(({ data, ms }) => {
      try {
        const d = JSON.parse(data);
        checkAuthFailure(cfg.provider, d);
        return { model: id, text: d.choices?.[0]?.message?.content || `ERROR: ${safeErr(d, 'error')}`, ms, tokens: d.usage?.total_tokens || 0 };
      } catch(e) { return { model: id, text: `PARSE: ${e.message}`, ms, tokens: 0 }; }
    });
  }

  return Promise.resolve({ model: id, text: `Unknown provider: ${cfg.provider}`, ms: 0, tokens: 0 });
}

// ── TOURNAMENT SYNTHESIS ───────────────────────────────────────────────────
// Round 1: All models in parallel
// Round 2: Gemini synthesizes all outputs into ONE definitive answer
async function synthesize(problem, options = {}) {
  const {
    models = Object.keys(MODELS),
    useFullContext = false,
    contextDirs = [],
    saveAs = null,
  } = options;

  const banner = `${'█'.repeat(60)}`;
  console.log(`\n${banner}\nMASTERBRAIN v2 — ${models.length} MODELS IN PARALLEL\n${banner}`);
  console.log(`Problem: ${problem.slice(0,120)}`);
  console.log(`Models:  ${models.join(', ')}`);
  console.log(`Context: ${useFullContext ? 'FULL CODEBASE' : 'minimal'}\n${'─'.repeat(60)}\n`);

  let contextStr = '';
  if (useFullContext) {
    process.stdout.write('Loading full codebase...');
    contextStr = loadFullContext(contextDirs);
    console.log(` ${(contextStr.length/1000).toFixed(0)}K chars`);
  }

  // ── ROUND 1: All models fire simultaneously ────────────────────────────
  console.log('ROUND 1 — Parallel launch:\n');
  const MODEL_TIMEOUT = 65000;
  const withTimeout = (id, p) => Promise.race([
    p,
    new Promise(res => setTimeout(() => res({ model: id, text: 'TIMEOUT', ms: MODEL_TIMEOUT, tokens: 0 }), MODEL_TIMEOUT))
  ]);

  // Skip models whose provider is currently marked dead (re-tries after cooldown)
  const aliveModels = models.filter(id => { const pr = MODELS[id]?.provider; return !isProviderDead(pr) && !(_budget && _budget.isThrottled(pr)); });
  const skipped = models.length - aliveModels.length;
  if (skipped > 0) console.log(`[masterbrain] skipping ${skipped} models from dead providers`);
  const jobs = aliveModels.map(id => {
    process.stdout.write(`  ⚡ ${id.padEnd(16)} launching...\n`);
    return withTimeout(id, callModel(id, problem, useFullContext ? contextStr : ''));
  });

  const results = await Promise.all(jobs);
  for (const r of results) { if (typeof r.text !== 'string') r.text = String(r.text == null ? '' : JSON.stringify(r.text)); }
  if (_budget) { for (const r of results) { const pr = MODELS[r.model]?.provider; if (!pr) continue; const t = String(r.text||''); const is429 = /429|rate.?limit|too many|quota|too large|exhaust/i.test(t); const ok = t && !t.startsWith('ERROR') && !t.startsWith('PARSE') && r.tokens > 0; _budget.record(pr, ok, is429); } }
  const round1Tokens = results.reduce((a, r) => a + r.tokens, 0);
  const round1Ms = Math.max(...results.map(r => r.ms));

  console.log(`\n${'─'.repeat(60)}`);
  console.log(`ROUND 1 RESULTS (${(round1Ms/1000).toFixed(1)}s | ${round1Tokens.toLocaleString()} tokens)`);
  console.log('─'.repeat(60));

  let combined = '';
  for (const r of results.sort((a,b) => a.ms - b.ms)) {
    const ok = r.text && !r.text.startsWith('ERROR') && !r.text.startsWith('PARSE') && !r.text.startsWith('Unknown');
    const status = ok ? '✅' : '❌';
    console.log(`\n${status} [${r.model.toUpperCase()}] ${r.ms}ms | ${r.tokens} tokens`);
    if (ok) console.log(r.text.slice(0, 800) + (r.text.length > 800 ? '\n...[truncated]' : ''));
    else console.log(r.text);
    combined += `\n\n### [${r.model.toUpperCase()} — ${r.ms}ms — ${r.tokens} tokens]\n${r.text}`;
  }

  // ── ROUND 2: Cluster leaders — pick strongest per angle group ───────────
  const goodResults = results.filter(r => r.text && !r.text.startsWith('ERROR') && r.tokens > 10);
  const angleGroups = {
    reason:  ['groq-deepseek','cf-deepseek-r1','hf-deepseek-r1','nim-nemotron-49b'],
    code:    ['groq-qwen3','cf-qwen-coder','qwen-coder','laguna','laguna-xs','cf-llama-70b'],
    context: ['gemini','jamba-large','minimax','cohere-r-plus','ling-1t'],
    insight: ['cohere','hermes-405b','nim-llama-405b','groq-compound'],
    quality: ['mistral','hf-novita','hf-fireworks','nim-nemotron-49b'],
  };
  const clusterLeaders = [];
  for (const [group, members] of Object.entries(angleGroups)) {
    const groupResults = goodResults.filter(r => members.includes(r.model));
    if (groupResults.length > 0) {
      const best = groupResults.sort((a,b) => b.tokens - a.tokens)[0];
      clusterLeaders.push(best);
    }
  }
  // Fill to 8 from any good result not already in cluster
  goodResults.forEach(r => { if (!clusterLeaders.find(l => l.model === r.model) && clusterLeaders.length < 8) clusterLeaders.push(r); });

  const synthCandidates = clusterLeaders.length >= 2 ? clusterLeaders : goodResults;
  console.log(`\nROUND 2 — Cluster leaders (${clusterLeaders.length}): ${clusterLeaders.map(r=>r.model).join(', ')}`);
  console.log(`\n${'═'.repeat(60)}\nROUND 3 — FINAL SYNTHESIS (Gemini unifying ${synthCandidates.length} cluster leaders)\n${'═'.repeat(60)}\n`);

  const synthInput = synthCandidates.map(r =>
    `### [${r.model.toUpperCase()} — ${r.tokens} tokens]\n${r.text}`
  ).join('\n\n');

  const synthPrompt = `You are the masterbrain synthesis intelligence. You have received outputs from ${synthCandidates.length} specialist AI models, each approaching the problem from a unique angle.

PROBLEM: ${problem}

MODEL OUTPUTS:
${synthInput}

YOUR TASK:
Synthesize ALL of these perspectives into ONE definitive, comprehensive, production-ready answer.
- Extract the strongest insight from each model
- Resolve any contradictions using your best judgment
- Combine complementary approaches
- Produce something more powerful and complete than any single model could alone
- Be specific and actionable

Deliver the final unified answer now:`;

  const SYNTH_PRIORITY = ['mistral','cerebras','cf-llama-70b','groq-deepseek','gemini','ai21','cohere'];
  const synthModelId = SYNTH_PRIORITY.find(m => {
    const prov = MODELS[m]?.provider || m;
    return !isProviderDead(prov) && MODELS[m];
  }) || 'mistral';
  console.log(`[masterbrain] synthesis model: ${synthModelId}`);
  let synthResult = await callModel(synthModelId, synthPrompt, '');
  if (typeof synthResult.text !== 'string') synthResult.text = String(synthResult.text == null ? '' : JSON.stringify(synthResult.text));
  if (!synthResult.text || synthResult.text.startsWith('ERROR') || synthResult.tokens < 10) {
    console.log('\nSynthesis model failed — using best individual model output');
    synthResult = [...goodResults].sort((a,b) => b.tokens - a.tokens)[0] || synthResult;
  }

  console.log(`\n${'█'.repeat(60)}`);
  console.log(`FINAL SYNTHESIS — ${synthModelId} | ${synthResult.ms}ms | ${synthResult.tokens} tokens`);
  console.log(`${'█'.repeat(60)}\n`);
  console.log(synthResult.text);

  const totalTokens = round1Tokens + synthResult.tokens;
  const fullOutput = combined + `\n\n${'═'.repeat(60)}\n## FINAL SYNTHESIS\n${'═'.repeat(60)}\n${synthResult.text}`;

  if (saveAs) {
    const outPath = `${OUTPUT_DIR}/${saveAs}`;
    const header = `# MASTERBRAIN v2 SYNTHESIS\n# Problem: ${problem}\n# Generated: ${new Date().toISOString()}\n# Models: ${models.join(', ')}\n# Total tokens: ${totalTokens.toLocaleString()}\n${'═'.repeat(60)}\n`;
    fs.writeFileSync(outPath, header + fullOutput);
    console.log(`\n💾 Saved → ${outPath}`);
  }

  fs.appendFileSync(`${MEMORY_DIR}/reasoning-log.jsonl`, JSON.stringify({
    ts: new Date().toISOString(),
    problem: problem.slice(0,200),
    models,
    totalTokens,
    totalMs: round1Ms,
    saved: saveAs || null
  }) + '\n');

  console.log(`\n${'█'.repeat(60)}`);
  console.log(`TOTAL TOKENS BURNED: ${totalTokens.toLocaleString()} across ${models.length}+1 models`);
  console.log(`${'█'.repeat(60)}\n`);

  return { results, synthesized: synthResult.text, totalTokens };
}

// ── TASK ROUTING — pick best models by task type ──────────────────────────
function routeModels(taskDescription) {
  // Always use all 17 models — maximum intelligence on every task
  return Object.keys(MODELS);
}

// ── CLI ────────────────────────────────────────────────────────────────────
if (require.main === module) {
const [,, mode, ...args] = process.argv;

if (mode === 'synth') {
  const problem = args.filter(a => !a.startsWith('--')).join(' ');
  const opts = {};
  args.forEach((a, i) => {
    if (a === '--full') opts.useFullContext = true;
    if (a === '--save') opts.saveAs = args[i+1];
    if (a === '--models') opts.models = args[i+1].split(',');
    if (a === '--route') opts.models = routeModels(args[i+1] || problem);
  });
  if (!opts.models) opts.models = routeModels(problem);
  synthesize(problem, opts).catch(console.error);

} else if (mode === 'models') {
  console.log('\nAvailable models:\n');
  for (const [id, cfg] of Object.entries(MODELS)) {
    console.log(`  ${id.padEnd(18)} ${cfg.provider.padEnd(12)} ${(cfg.model||'cli').slice(0,45)}`);
  }

} else {
  console.log(`
MASTERBRAIN v2 — 12 Models | Tournament Synthesis | Zero Cost

Commands:
  node masterbrain.js synth "problem"              # auto-route to best models
  node masterbrain.js synth "problem" --full       # feed entire codebase as context
  node masterbrain.js synth "problem" --save out.md
  node masterbrain.js synth "problem" --models groq-deepseek,gemini,hermes-405b
  node masterbrain.js synth "problem" --route cog  # route by task type: cog/review/design/optimize
  node masterbrain.js models                       # list all 12 models

Models (all free — 17 total):
  groq-deepseek   groq-qwen3    groq-llama4   groq-gptoss   groq-compound
  mistral         gemini        cerebras      codex
  hermes-405b     nemotron-120b qwen-coder    gptoss-120b
  ling-1t         minimax       nemotron-reasoning  hunyuan
`);
}

}

module.exports = { synthesize, loadFullContext, callModel, routeModels, MODELS, validateProviders, getProviderHealth, isProviderDead, markProviderDead };
