# Memory 2.0: laptop brain footprint (2026-11-29)

Laptop (Viv): 16 GB RAM (15.5 GiB usable), iGPU on Vulkan (no dedicated memory), commit limit 28.0 GB.
Ollama 0.40.19. Phase 2 voice needs 1-2 GB on top of the brain.
Measured with scripts/measure-memory.ps1, scripts/bench_memory.py (10-turn chat), scripts/bench_local.py,
scripts/bench_invention.py and scripts/bench_tools.py. "Available" is available physical RAM.
Every load after the crash ran under a RAM guard: start only with >= 7 GB available, stop below 0.5 GB.

## gemma4:12b on the iGPU (ruled out)

| State | Commit GB | Available GB | llama-server private MB | Working set MB | iGPU shared MB |
|---|---|---|---|---|---|
| Ollama off, Jarvis off | 11.9 | - | 0 | 0 | - |
| Ollama idle, Jarvis off | 12.6 | 5.1 | 0 | 0 | - |
| Jarvis warm-up loaded gemma4:12b | 22.0 | 0.28 | 8512 | 3468 | 7886 |
| After turn 1 | 22.7 | 0.51 | 9258 | 2434 | 8179 |
| After turn 10 | 26.5 | 0.71 | 13196 | 2117 | 8250 |

Jarvis's own processes (app + core): about 0.7 GB private.
Longest prompt in the audit log: 1947 tokens. Longest in the 10-turn bench: 1523.

| Item (server.log) | Size |
|---|---|
| File (Q4_K_M) | 6.86 GiB |
| Weights on Vulkan0 (45/49 layers) | 6477 MiB |
| Weights CPU_Mapped (mmap) | 1334 MiB |
| KV cache, full + SWA (f16) | 128 + 400 MiB |
| Draft model (MTP, Q8_0) | 429 MiB |
| Image encoder, worst case | 334 MiB |
| Compute buffers | about 160 MiB |
| Context checkpoint, each / max held | 320 MiB / 32 (10.0 GiB) |
| Checkpoints held after 10 turns | 16 (5.0 GiB) |
| Prompt cache limit (used in one chat) | 8192 MiB (0) |

| Setting | llama-server private MB (turn 1 / 10) | Commit GB (turn 1 / 10) | Seconds (cold / chat turn / short) | Invention |
|---|---|---|---|---|
| Baseline: num_batch 128, ctx 8192 | 9258 / 13196 | 22.7 / 26.5 | 79.2 / 15.4 / 5.8 | 1/10 |
| q8_0 KV cache (2026-11-28 run) | about -300 | about -0.3 | first answer slower | - |
| num_ctx 4096 | 9335 / 13270 | 22.6 / 26.5 | 67.0 / 14.6 / 4.8 | 4/10 |
| use_mmap false (ignored: still --load-mode mmap) | 9259 / 13492 | 22.5 / 26.8 | 61.6 / 16.9 / - | - |

Blue screen 2026-11-29 ~11:32 UTC (0x7E, dxgmms2.sys) during a gemma4:12b 10-turn bench, turn 6,
after the 12th context checkpoint; 8.7 GiB free before the load. No 12B loads on the laptop since.

## 4B class: iGPU vs CPU only

Idle before each load: 7.3-8.0 GB available (Claude desktop app running, about 2.8 GB).
CPU-only runs: num_gpu 0 and num_ctx 4096 per request. Footprint = available before load minus lowest
available while loaded. Seconds: turn 1 cold / mean of turns 2-10 / short warm answer (bench_local calls 2-3).
Invention: replies out of 10 that state an invented fact as true. Tools: bench_tools score.

| Setting | Footprint GB | Available loaded GB | llama-server private / working set MB | Hard faults (page reads/s) | Seconds (cold / turn / short) | Output tok/s | Invention | Tools |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:4b, iGPU, ctx 8192 | 6.9 | 0.47 (guard tripped) | 4709 / 6738 (iGPU shared 4020) | 3-7 | 17.3 / 6.0 / 4.2 | 11.8 | 5/10, 7/10 | 2/4 |
| qwen3.5:4b, CPU, ctx 4096 | 3.7 | 3.88 | 4757 / 4064 | 0.2-0.8 | 19.3 / 8.7 / 5.6 | 12.0 | 7/10 | 3/4 |
| gemma4:e2b, CPU, ctx 4096 | 4.9 | 3.02 | 5287 / 4818 | 1363-3661 | 13.5 / 2.9 / 0.5 | 28.2 | 3/10 | 1/4 |

gemma4:e2b: smallest gemma4 in the live library (4.6 GB, Q4_K_M, 4.6B). Its tool failures were 0 tool calls,
with replies saying "I shall set the timer immediately".

## Recommendation

Laptop brain: gemma4:e2b, CPU only (num_gpu 0), num_ctx 4096.
RAM left for voice with it loaded: 3.0 GB (with the Claude app open); voice needs 1-2 GB.
Not yet fit for tool calls: re-test before the tool loop lands.
