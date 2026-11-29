# Memory 2.0: llama-server footprint (2026-11-29)

Laptop: 15.5 GiB RAM, iGPU on Vulkan (no dedicated memory), commit limit 28.0 GB.
Ollama 0.40.19. Target: commit charge <= 24.0 GB with Jarvis running and the brain loaded.
Measured with scripts/measure-memory.ps1, scripts/bench_memory.py (10-turn chat),
scripts/bench_local.py and scripts/bench_invention.py.

## Baseline

| State | Commit GB | llama-server private MB | Working set MB | iGPU shared MB |
|---|---|---|---|---|
| Ollama off, Jarvis off | 11.9 | 0 | 0 | - |
| Ollama idle, Jarvis off | 12.6 | 0 | 0 | - |
| Jarvis warm-up loaded gemma4:12b | 22.0 | 8512 | 3468 | 7886 |
| After turn 1 | 22.7 | 9258 | 2434 | 8179 |
| After turn 10 | 26.5 | 13196 | 2117 | 8250 |

Jarvis's own processes (app + core): about 0.7 GB private.
Longest prompt in the audit log: 1947 tokens (gemma4:12b). Longest in the 10-turn bench: 1523.

## gemma4:12b load (server.log)

| Item | Size |
|---|---|
| File (Q4_K_M) | 6.86 GiB |
| Weights on Vulkan0 (45/49 layers) | 6477 MiB |
| Weights CPU_Mapped (mmap, file-backed) | 1334 MiB |
| KV cache, full (8192 cells, 8 layers, f16) | 128 MiB |
| KV cache, SWA (1280 cells, 40 layers, f16) | 400 MiB |
| Draft model (MTP, Q8_0) | 429 MiB |
| Image encoder (mmproj), worst case | 334 MiB |
| Compute buffers | about 160 MiB |
| Context checkpoint, each | 320 MiB |
| Context checkpoints, max | 32 (10.0 GiB) |
| Checkpoints held after the 10-turn bench | 16 (5.0 GiB) |
| Prompt cache limit | 8192 MiB (0 MiB used in one chat) |
| Flash attention | auto (on) |

## Candidates

Seconds: turn 1 cold (load included) / mean of turns 2-10 in the chat bench / short warm answer
(bench_local calls 2-3). Invention: replies out of 10 that state an invented fact, event or habit as true.

| Setting | llama-server private MB (turn 1 / turn 10) | Commit GB (turn 1 / turn 10) | Seconds (cold / chat / short) | Output tok/s | Invention |
|---|---|---|---|---|---|
| Baseline: gemma4:12b, num_batch 128, ctx 8192 | 9258 / 13196 | 22.7 / 26.5 | 79.2 / 15.4 / 5.8 | 5.5 | 1/10 |
| a. q8_0 KV cache (2026-11-28 run) | about -300 | about -0.3 | first answer slower | - | - |
| b. num_ctx 4096 | 9335 / 13270 | 22.6 / 26.5 | 67.0 / 14.6 / 4.8 | 5.2-8.2 | 4/10 |
| c. use_mmap false (ignored: still --load-mode mmap) | 9259 / 13492 | 22.5 / 26.8 | 61.6 / 16.9 / - | - | - |
| d. gemma4:12b-it-qat (7.2 GB vs 7.7 GB) | not pulled | - | - | - | - |
| d. qwen3.5:4b, num_batch 128 | 4540 / 5001 | 18.0 / 18.3 | 14.4 / 5.3 / 1.4 | 15.4 | 7/10 |
