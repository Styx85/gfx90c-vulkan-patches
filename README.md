# llama.cpp Vulkan patches for GCN APUs (gfx90c / Vega iGPU)

Three small patches for `ggml-vulkan` that speed up prompt processing on AMD GCN APUs
(tested: Ryzen 5 5600G with Vega 7 and Ryzen 7 5700G with Vega 8, both gfx90c, Mesa RADV). On b13630 the gain is
20 to 33 % on the 5600G and 3 to 11 % on the [5700G](#results-on-a-ryzen-7-5700g). Token generation speed stays the same; for that, see
[speculative decoding](#speculative-decoding-faster-token-generation-no-patch-needed), which made it 1.3 to 2 times as fast here.

They only take effect on **AMD GCN + UMA (integrated GPU)** with an open-source driver (`0002`: RADV only; everything was
tested with RADV only). On any other GPU the code path is unchanged.

> **Update 22 Dec 2026:** ported to llama.cpp `b13630`. The former `0002` and `0004` are now one patch, and `0005` only
> applies to prefill batches of more than 128 rows. The older set for `b12542` is kept in `patches/b12542/`.

> **Update 19 Dec 2026:** the first version of `0001` made models with attention head size 512 (Gemma 4) *slower* at long
> context. Please use the current patches. Found by [Alain-L](https://github.com/Alain-L) in
> [issue 1](https://github.com/Styx85/gfx90c-vulkan-patches/issues/1), thank you!

> **How this was made:** these patches are the result of an AI-assisted trial-and-error tuning session
> (Claude Code agents measuring on real hardware). Every change was benchmarked and checked with
> `test-backend-ops` on one device; Alain-L tested them on a second one. They are shared as-is in case they help others with the same hardware.
> Not submitted upstream.

## Patches

| File | Change |
|---|---|
| `0001` | Flash attention prefill: keep small row blocks on GCN APUs also for long KV (upstream doubles them at n_kv ≥ 1024), only for head sizes up to 128, and for 256 below 3072 KV |
| `0002` | Matmul (quantized and f32/f16/bf16): 64×128 tile computed by two waves as the *large* tile, used for batches > 64 tokens. Only without integer dot product, which gfx90c lacks |
| `0005` | Flash attention prefill: 32-row blocks for head size 256, batches > 128 tokens, n_kv ≥ 1024 |

`0003` (one wave per FA workgroup for head size ≥ 256) was dropped because it made Gemma 4 prefill much slower at long
context. `0004` is now part of `0002`.

**Is this still needed?** Yes, on this GPU. llama.cpp got its own GCN matmul changes in December
([#33784](https://github.com/ggml-org/llama.cpp/pull/33784), [#34197](https://github.com/ggml-org/llama.cpp/pull/34197)),
but unpatched `b13630` is still clearly slower here for the q4_0 and Q4_K_M models below.

## Results (Ryzen 5 5600G, RADV / Mesa 26.1.6, `llama-bench -ngl 99 -fa 1 -ub 512 -p 512 -n 64`, t/s)

Measured on 22 Dec 2026, llama.cpp b13630, interleaved rounds: median of three at context 0, mean of two at 8192, one at 16384.

**Prompt processing (pp512)**

| Model | Context | unpatched | **patched** |
|---|---:|---:|---:|
| gemma-4-12b-it QAT q4_0 | 0 | 62.8 | **83.3 (+33 %)** |
| | 8192 | 52.1 | **65.9 (+27 %)** |
| | 16384 | 46.8 | **57.7 (+23 %)** |
| gemma-4-E4B-it QAT q4_0 | 0 | 274 | **352 (+29 %)** |
| | 8192 | 231 | **284 (+23 %)** |
| | 16384 | 204 | **245 (+20 %)** |
| Qwen3.5-9B Q4_K_M | 0 | 96.0 | **116.0 (+21 %)** |
| | 8192 | 81.0 | **97.5 (+20 %)** |
| | 16384 | 69.5 | **84.9 (+22 %)** |

**Token generation (tg64)** is the same as unpatched within 1 % (Gemma 12B 5.6 / 5.1 / 5.0, E4B 14.4 / 13.1 / 12.1,
Qwen 8.3 / 7.8 / 7.3 at the three depths).

Correctness on b13630: `test-backend-ops` FLASH_ATTN_EXT 6361/6361, MUL_MAT 3193/3193, MUL_MAT_ID 1780/1780.

### Results on a Ryzen 7 5700G

Measured by [Alain-L](https://github.com/Alain-L) (Vega 8, Mesa 26.2.4) on b13630 with the same `llama-bench` settings, mean of two
runs, see [issue 1](https://github.com/Styx85/gfx90c-vulkan-patches/issues/1). pp512 in t/s:

| Model | Context | unpatched | 0001 + 0002 | **all three** |
|---|---:|---:|---:|---:|
| Qwen3.5-9B Q4_K_M | 0 | 114.7 | 126.8 (+10.5 %) | **125.1 (+9.0 %)** |
| | 8192 | 90.6 | 99.2 (+9.5 %) | **100.6 (+11.1 %)** |
| | 16384 | 74.0 | 78.6 (+6.3 %) | **81.1 (+9.6 %)** |
| Qwen4-35B-A3B (custom mixed quant, 20.7 GB) | 0 | 139.7 | 143.7 (+2.9 %) | **145.3 (+4.0 %)** |
| | 8192 | 114.6 | 118.1 (+3.0 %) | **117.5 (+2.5 %)** |
| | 16384 | 108.6 | 112.9 (+4.0 %) | **112.7 (+3.9 %)** |
| Gemma 4 26B-A4B UD-Q4_K_XL | 16384 | 97.6 | 102.5 (+5.0 %) | **101.7 (+4.1 %)** |

The unpatched Qwen3.5 values at 8192 and 16384 are single runs. Token generation is unchanged within 1 %, and `test-backend-ops`
passes there too (FLASH_ATTN_EXT 6361/6361, MUL_MAT 3193/3193). The gain is smaller than on the 5600G; the reason is not known.
`0005` helps there only with Qwen3.5 at long context.

### Older measurements (5600G)

The older numbers below were measured on 19 Dec 2026 with llama.cpp 41d8297 and the older patch set. They were not repeated on b13630.

**Which numbers apply to which version**

| llama.cpp | Patch set | pp512 gain | Measured |
|---|---|---|---|
| `b13630` (22 Dec 2026) | `patches/` | +20 to +33 % (5600G) | 22 Dec 2026, Mesa 26.1.6, three models |
| `b13630` (22 Dec 2026) | `patches/` | +3 to +11 % (5700G) | 27 Dec 2026, Mesa 26.2.4, three models, by Alain-L |
| `41d8297` (19 Nov) up to `aa631e031` (30 Nov 2026) | `patches/b12542/` | +17 to +33 % (5600G) | 19 Dec 2026 on `41d8297`, Mesa 26.1.6, five models |

The "+27 to +62 %" stated here earlier came from the first patch version on `41d8297` with the older Mesa 25.0.7 and one model
(Gemma 4 12B, context 0 and 4096). It no longer applies.

### Which block size for which head size

Flash attention op, batch 512, f16 KV, time in ms at n_kv 8192 (KV heads × GQA ratio: 8×2 up to head size 256, 4×4 for 320 and 384,
1×16 for 512, so compare within a row only):

| Head size | 8 rows | 16 rows | 32 rows | used now |
|---:|---:|---:|---:|---|
| 128 | **56** | 73 | 74 | 8 |
| 192 | 113 | **65** | 74 | 16 (upstream) |
| 256 | 138 | 117 | **89** | 32 |
| 320 | 213 | **132** | 160 | 16 (upstream) |
| 384 | 229 | **156** | 469 | 16 (upstream) |
| 512 | 322 | **198** | 1270 | 16 (upstream) |

More rows mean K and V are read from memory less often, but a shader can use at most 256 vector registers. At head size 256,
32 rows use exactly 256 without spilling. At 320 and above they spill (a little at 320, heavily at 384 and 512), which explains
the jump there. This depends on the Mesa version, so a driver update may move the limit. For head sizes up to 64 the shader
works differently, and 4 rows were the best choice in most cases.

### Small models (41d8297)

Same setup, Q4_K_M, mean of three interleaved rounds. pp512 in t/s ("first version" = `0001` without the head size limit):

| Model (head size) | Context | unpatched | first version | **`b12542` set** | tg64 unpatched → `b12542` set |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B (128) | 0 | 1137 | 1332 (+17 %) | **1330 (+17 %)** | 101 → 101 |
| | 4096 | 322 | 418 (+30 %) | **425 (+32 %)** | 41 → 41 |
| | 16384 | 100 | 120 (+20 %) | **121 (+21 %)** | 15 → 15 |
| Qwen3-1.7B (128) | 0 | 440 | 545 (+24 %) | **544 (+24 %)** | 39 → 39 |
| | 4096 | 223 | 291 (+31 %) | **291 (+31 %)** | 25 → 25 |
| | 16384 | 92 | 120 (+32 %) | **120 (+32 %)** | 12 → 12 |
| gemma-3-1b (256) | 0 | 836 | 1014 (+21 %) | **1011 (+21 %)** | 45 → 45 |
| | 4096 | 725 | 886 (+22 %) | **867 (+20 %)** | 43 → 43 |
| | 16384 | 567 | 671 (+18 %) | **684 (+21 %)** | 41 → 41 |

On gemma-3-1b, 32 rows are about 2 % slower than 8 rows at 4096 and 2 % faster at 16384.

### Matmul op (41d8297)

`test-backend-ops perf`, MUL_MAT m=4096 n=512 k=14336, TFLOPS, unpatched → patched: q4_0 1.43 → 1.97, q4_K 1.39 → 1.86,
q6_K 1.26 → 1.65, f16 1.24 → 1.54. A few very small formats do not gain: iq2_s is about 1 % slower, iq2_xs, iq1_s and iq1_m
about 4–5 % slower.

Token generation is memory-bandwidth bound on this APU (~45 GB/s), so the patches don't speed it up.

## Speculative decoding (faster token generation, no patch needed)

The patches speed up the prompt only. For token generation, llama.cpp's built-in MTP (multi-token prediction) speculative decoding helps a lot on this APU:
a small helper predicts the next tokens and the big model checks them in one pass, so memory is read less often per token.

Measured on 19 Dec 2026 with 41d8297 and the older patch set, `-c 12288`, temperature 0, one run each, on three real German documents
(1-page invoice, 4-page official letter, 4-page contract; about 700, 3900 and 4600 prompt tokens). Token generation in t/s,
in brackets total time including the prompt:

| Model | Task | Invoice | Letter | Contract |
|---|---|---:|---:|---:|
| gemma-4-12b-it QAT q4_0 | JSON metadata | 5.3 → **11.0** (61 → 34 s) | 5.2 → **9.6** (97 → 77 s) | 5.2 → **9.0** (104 → 87 s) |
| | summary | 5.4 → **9.4** (39 → 27 s) | 5.2 → **7.8** (88 → 77 s) | 5.2 → **8.2** (105 → 91 s) |
| gemma-4-E4B-it QAT q4_0 | JSON metadata | 13.6 → **26.1** (25 → 14 s) | 13.2 → **26.6** (49 → 30 s) | 12.9 → **21.5** (29 → 23 s) |
| | summary | 13.8 → **22.9** (16 → 11 s) | 13.4 → **19.0** (24 → 20 s) | 13.3 → **17.1** (26 → 23 s) |
| | transcribe page image | 13.8 → **23.8** (56 → 36 s) | – | – |
| Qwen3.5-9B Q4_K_M | JSON metadata | 7.9 → **11.8** (39 → 29 s) | 7.7 → **10.0** (55 → 53 s) | 7.7 → **10.3** (68 → 65 s) |
| | summary | 8.0 → **10.9** (32 → 26 s) | 7.8 → **10.6** (59 → 56 s) | 7.8 → **10.4** (65 → 63 s) |
| | transcribe page image | 8.0 → **13.3** (108 → 74 s) | – | – |

19 of 20 answers were identical to the run without speculation; one E4B summary was worded differently. One E4B JSON answer hit the
500-token limit in both runs. Predictable text (JSON,
transcription) gains most, free text least. Qwen reads the prompt about 7 % slower with MTP (3 % for the page image), so long prompts with short
answers gain little there.

Best settings here (`--spec-draft-p-min` stops drafting when the helper is unsure):

| Model | Helper | Options (plus `--spec-type draft-mtp`) |
|---|---|---|
| Gemma 4 12B | [google/gemma-4-12B-it-qat-q4_0-unquantized-assistant](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized-assistant), q4_0, 323 MB | `-md helper.gguf -ngld 99 --spec-draft-n-max 4 --spec-draft-p-min 0.75` |
| Gemma 4 E4B | [google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant), q8_0, 99 MB | same |
| Qwen3.5 9B | built into [unsloth/Qwen3.5-9B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) | `--spec-draft-n-max 2` |

The Gemma helpers were converted with `convert_hf_to_gguf.py --outtype bf16` and then `llama-quantize`. With transformers 4.57.6
the conversion failed until the empty `extra_special_tokens` list was removed from `tokenizer_config.json`.

## Use

Base: llama.cpp tag `b13630` (22 Dec 2026). Apply one after another (0005 builds on 0001):

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout b13630
for p in /path/to/patches/000*.patch; do git apply "$p"; done
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-bench
```

For versions between `41d8297` (19 Nov) and `aa631e031` (30 Nov 2026), e.g. tag `b12542`, use the four patches in
`patches/b12542/`. Commits between that and `b13630` were not tested with either set.

When comparing builds, run each from its own build directory (or set `LD_LIBRARY_PATH`): copied binaries keep an
absolute RUNPATH to the original build folder and silently load the wrong `libggml-vulkan.so`.

The current patches were tested on a Ryzen 5 5600G and, by Alain-L, on a Ryzen 7 5700G. Other GCN APUs (e.g. Raven/Picasso) will probably behave similarly but are untested.
Feedback with numbers from other devices is welcome via issues.

## License

MIT, like llama.cpp.
