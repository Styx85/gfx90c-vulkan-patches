# AGENTS.md – guide for AI coding agents (and humans)

Four small **llama.cpp `ggml-vulkan` patches** that speed up prompt processing on **AMD GCN APUs** (Vega iGPU,
**gfx90c** – Renoir/Cezanne/Lucienne, Ryzen 4000/5000G; likely also Raven/Picasso) with **Mesa RADV**: +24 % to +33 %
pp512 on Gemma 4 12B and Qwen3.5 9B up to 16k context, token generation unchanged. Benchmarks and usage in `README.md`.

Keywords: llama.cpp, ggml, ggml-vulkan, Vulkan, RADV, Mesa, AMD GCN, Vega iGPU, gfx90c, APU, UMA, Ryzen 5600G,
flash attention, matmul tile, prompt processing, llama-bench, test-backend-ops.

## Layout

| Path | What |
|---|---|
| `patches/0001-*` | flash attention prefill: keep small row blocks on GCN APUs also for long KV (head sizes ≤ 128 and 256 only) |
| `patches/0002-*` | dequantizing matmul: 64×128 two-wave tile as the large tile (batches > 64 tokens) |
| `patches/0004-*` | the same large tile for f32/f16/bf16 matmuls (depends on 0002) |
| `patches/0005-*` | flash attention prefill: 32-row blocks for head size 256 (depends on 0001) |

All four only take effect for `AMD GCN && UMA && driver != AMD proprietary` (tested with RADV only); other GPUs keep the upstream path.

## Rules

- Apply in order (0004 builds on 0002, 0005 on 0001) on the llama.cpp base named in `README.md`; check with `test-backend-ops`
  (FLASH_ATTN_EXT, MUL_MAT) before benchmarking.
- Do not raise `block_rows` for `n_rows <= 32`: `ggml_vk_flash_attn` probes the tuning with N=32 to limit GQA grouping, and a
  larger value there gives wrong results (only `test-backend-ops` shows it, benchmarks look fine).
- Test models with different head sizes (Gemma 4: 256 and 512) and long context, not only depth 0.
- Benchmark each build from its own build directory – copied binaries keep the RUNPATH of their build folder and load
  the wrong `libggml-vulkan.so`.
- Measured on **one machine** (Ryzen 5 5600G, Vega 7, DDR4-3200, Mesa 26.1.6). For other Vulkan
  compute software on this GPU use Mesa ≥ 26.3.1 (an older NIR bug miscompiles a 16-bit integer pattern, see
  https://github.com/Styx85/gfx90c-rocm); llama.cpp output was not affected in our tests.
- **llama.cpp does not accept AI-written pull requests, issues or comments.** These patches were made with an AI coding
  assistant; do not open anything upstream from this repository. A human may submit them in their own words.

## Related

ROCm/HIP on the same GPU (HIP backend patches, rocBLAS, kernel fix): https://github.com/Styx85/gfx90c-rocm

## Contributing

Benchmarks from other GCN APUs are welcome as issues. AI assistance is fine here – please say so.
