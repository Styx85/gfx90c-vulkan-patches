# AGENTS.md – guide for AI coding agents (and humans)

Three small **llama.cpp `ggml-vulkan` patches** that speed up prompt processing on **AMD GCN APUs** (Vega iGPU,
**gfx90c** – Renoir/Cezanne/Lucienne, Ryzen 4000/5000G; likely also Raven/Picasso) with **Mesa RADV**: +20 % to +33 %
pp512 on a Ryzen 5 5600G and +3 % to +11 % on a Ryzen 7 5700G (three models each, up to 16k context), token generation unchanged. Benchmarks and usage in `README.md`.

Keywords: llama.cpp, ggml, ggml-vulkan, Vulkan, RADV, Mesa, AMD GCN, Vega iGPU, gfx90c, APU, UMA, Ryzen 5600G,
flash attention, matmul tile, prompt processing, llama-bench, test-backend-ops.

## Layout

| Path | What |
|---|---|
| `patches/0001-*` | flash attention prefill: keep small row blocks on GCN APUs also for long KV (head sizes ≤ 128, and 256 below 3072 KV) |
| `patches/0002-*` | 64×128 two-wave tile as the large matmul tile for all types (batches > 64 tokens, no integer dot product) |
| `patches/0005-*` | flash attention prefill: 32-row blocks for head size 256, batches > 128 rows (depends on 0001) |
| `patches/b12542/` | older set of four patches for llama.cpp from 19 to 30 Nov 2026 |

All only take effect for `AMD GCN && UMA` with an open-source driver (0002: RADV only); other GPUs keep the upstream path.

## Rules

- Base is llama.cpp `b13630` (22 Dec 2026). On a newer version re-measure plain upstream first: it has had its own GCN matmul
  changes since December (see `README.md`), so parts of these patches may become unnecessary.
- Apply in order (0005 builds on 0001); check with `test-backend-ops`
  (FLASH_ATTN_EXT, MUL_MAT, MUL_MAT_ID) before benchmarking.
- Do not raise `block_rows` for small `n_rows`: `ggml_vk_flash_attn` probes the tuning with N=32 (GQA grouping) and with small
  batches (query folding) and uses the answer as a limit. In the November base a larger value at N=32 gave wrong results that
  only `test-backend-ops` showed. `0005` therefore starts above 128 rows.
- Test models with different head sizes (Gemma 4: 256 and 512) and long context, not only depth 0.
- Benchmark each build from its own build directory – copied binaries keep the RUNPATH of their build folder and load
  the wrong `libggml-vulkan.so`.
- Measured on **two machines**: Ryzen 5 5600G (Vega 7, DDR4-3200, Mesa 26.1.6) and, by Alain-L, Ryzen 7 5700G (Vega 8, Mesa 26.2.4).
  Why the gain is smaller on the 5700G is not known. For other Vulkan
  compute software on this GPU use Mesa ≥ 26.3.2 (older versions have bugs that can silently compute wrong values, see
  https://github.com/Styx85/gfx90c-rocm); llama.cpp output was not affected in our tests.
- **llama.cpp does not accept AI-written pull requests, issues or comments.** These patches were made with an AI coding
  assistant; do not open anything upstream from this repository. A human may submit them in their own words.

## Related

ROCm/HIP on the same GPU (HIP backend patches, rocBLAS, kernel fix): https://github.com/Styx85/gfx90c-rocm

## Contributing

Benchmarks from other GCN APUs are welcome as issues. AI assistance is fine here – please say so.
