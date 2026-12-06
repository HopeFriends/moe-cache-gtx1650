# MoE inference on a GTX 1650 (4 GB VRAM)

**70–74 tokens/sec on a real laptop GTX 1650 with an 8B MoE model!**

This repository documents an experimental Windows build of the [GenerelSchwerz llama.cpp MoE-cache fork](https://github.com/GenerelSchwerz/llama.cpp/tree/moe-cache), compiled for NVIDIA Turing (SM 7.5). The goal is fast local inference on older, inexpensive hardware, particularly for interactive RPGs.

## Tested hardware

| Component | Configuration |
|---|---|
| Laptop | Acer Nitro AN515-54 |
| GPU | NVIDIA GeForce GTX 1650, 4 GB dedicated VRAM |
| CPU | Intel Core i5-9300H, 4 cores / 8 threads |
| RAM | 32 GB |
| OS | Windows 10, WDDM |
| CUDA build | CUDA 13.2, SM 75 |
| Driver during testing | 621.47 |
| Test date | December 6, 2026 |

## Real benchmark results

Model: [AtomicChat/LFM2.5-8B-A1B-GGUF](https://huggingface.co/AtomicChat/LFM2.5-8B-A1B-GGUF), Q3_K_M (~4.1 GB on disk), single request, no speculative decoding, thinking disabled.

| Test | New prompt tokens | Reused tokens | Prompt time | Output tokens | Generation speed |
|---|---:|---:|---:|---:|---:|
| Short English RPG prompt, 4K context | 39 | 0 | 0.68 s | 512 | 74.40 tok/s |
| Long prompt, 8K context, batch 512 (cold) | 2887 | 0 | 11.82 s | 256 | 70.22 tok/s |
| Same request, warm cache | 4 | 2883 | 0.070 s | 256 | 71.24 tok/s |
| Same request, repeated | 4 | 2883 | 0.069 s | 256 | 71.28 tok/s |

Warm requests took about **3.65 seconds** for prompt processing and generation combined, versus 15.45 seconds cold. These are server timings, not end-to-end streaming latency measurements. GPU memory usage around 3451 MiB was observed during the 8K tests.

The repeated prompt was synthetic and identical across runs; a real conversation changes the suffix, so reuse will vary. Logs confirmed restored context checkpoints. Expert-cache telemetry reported zero caches/hits/misses in this LFM run, so we do not attribute the measured speedup to expert-cache hits or claim a measured expert-cache hit rate.

## 1. Get the Windows build

Open this repository's [GitHub Actions](https://github.com/HopeFriends/moe-cache-gtx1650/actions), select **Build MoE Cache GTX 1650**, and download the artifact `llama-moe-cache-GTX1650-CUDA` from a successful run (sign-in may be required). If expired, use **Run workflow** on your fork to build it again. Extract the executable and matching runtime DLLs into one folder. The workflow retains artifacts for 7 days. It does not currently package OpenSSL DLLs, so those may need to be supplied separately.

The tested build used the upstream revision `f3f31a788f05d99f9404afe90f9de4baaa2f6e6f`, CUDA architecture 75, static llama/ggml libraries, and disabled dynamic backend loading and UI build. The workflow also removes an incompatible `explicit` constructor specifier from `common_ngram_chain_policy` for MSVC. See [build.yml](.github/workflows/build.yml) for the exact build recipe. GitHub Actions was used to avoid downloading the full local Visual Studio/CUDA development toolchain.

Requirements:
- Compatible NVIDIA driver; verify using `nvidia-smi`.
- CUDA runtime DLLs from the matching build/toolkit (including cuBLAS).
- Microsoft Visual C++ x64 runtime.
- Matching x64 OpenSSL 3 runtime DLLs, including `libssl-3-x64.dll` and `libcrypto-3-x64.dll`, if dynamically linked.

Obtain dependencies from trusted sources or the build environment, not random DLL download websites. Do not mix CUDA runtime versions.

Verify:
```powershell
.\llama-server.exe --list-devices
```

Expected: CUDA0, NVIDIA GeForce GTX 1650, approximately 4095 MiB total VRAM.

```powershell
.\llama-server.exe --help | Select-String "moe-expert-cache|reasoning"
```

## 2. Download the tested model

Run in PowerShell from the extracted server directory. All commands below are single-line commands.

```powershell
New-Item -ItemType Directory -Force models | Out-Null
```

```powershell
curl.exe -L -C - "https://huggingface.co/AtomicChat/LFM2.5-8B-A1B-GGUF/resolve/main/lfm25-8b-a1b-Q3_K_M.gguf" -o "models\lfm25-8b-a1b-Q3_K_M.gguf"
```

## 3. Start the server

Close other GPU-heavy applications first. The following is the tested 8K profile, not a universal configuration for other models.

```powershell
.\llama-server.exe -m ".\models\lfm25-8b-a1b-Q3_K_M.gguf" --host 127.0.0.1 --port 8080 -c 8192 -b 512 -ub 256 -np 1 -t 4 -ngl all -ncmoe 32 --fit off -fa on -ctk q8_0 -ctv q8_0 -kvo --load-mode none --no-warmup --cache-ram 0 --moe-expert-cache-size 24 --moe-expert-cache-host-pinned-mb 0 --spec-type none --jinja --reasoning off --reasoning-budget 0 -lv 4 2>&1 | Tee-Object -FilePath ".\lfm-batch512.log"
```

Keep the server bound to localhost; it is not configured for authenticated remote access.

In another PowerShell window:

```powershell
curl.exe http://127.0.0.1:8080/health
```

Expected: `{"status":"ok"}`.

## 4. Test generation and context reuse

```powershell
1..3 | ForEach-Object { $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/chat/completions" -Method Post -ContentType "application/json" -Body (@{messages=@(@{role="system";content=("You are an RPG game master. World history: "+("The ancient kingdom contains seven cities, mysterious forests, powerful guilds and rival noble families. "*150))},@{role="user";content="I enter the capital city. Describe what happens next."});max_tokens=256;temperature=0.2;top_k=80;repeat_penalty=1.05;stream=$false;cache_prompt=$true} | ConvertTo-Json -Depth 10); Write-Host "TEST $_"; $r.choices[0].message.content; $r.timings | Format-List }
```

Inspect `predicted_per_second`, `prompt_ms`, and `cache_n`. To measure a cold request, restart the server before the test. For a short prompt replace the messages with an ordinary chat request.

OpenAI-compatible API base URL: `http://127.0.0.1:8080/v1`.

## Troubleshooting

- **Exit code C0000135 / no console output:** a runtime DLL is missing. Inspect the executable with [Dependencies](https://github.com/lucasg/Dependencies). Our build initially lacked both OpenSSL DLLs.
- **CUDA out of memory:** close other GPU applications, restart the server and try `-c 4096 -b 256 -ub 128`, then reduce the expert-cache size to 12 or lower if necessary. Change one variable at a time.
- **Empty answer:** inspect the entire response, including `reasoning_content`. Thinking consumed all 512 output tokens in an early test; disabling reasoning solved this.
- **PowerShell NativeCommandError:** native stderr logging can be displayed as an error record even while the server works. Check the health endpoint and actual process exit code.
- **Poor Russian/Ukrainian output:** LFM produced good English prose but poor Russian in our test. This is a model-quality limitation, not evidence of a GPU fault.
- **Slow first response:** cold prefill is separate from generation speed; reuse a stable prompt prefix where possible.

## What's next?

- Test multilingual MoE models such as Qwen3.6-35B-A3B with smaller quantizations.
- Measure realistic multi-turn RPG prompts and longer contexts.
- Compare quality, RAM/VRAM use, cold prefill and warm decode.

No speed claims are made for these untested models. Results depend on the model, hardware, context, driver, quantization and configuration.

## Credits and reproducibility

- [GenerelSchwerz/llama.cpp — MoE-cache](https://github.com/GenerelSchwerz/llama.cpp/tree/moe-cache)
- [Upstream 4 GB setup guide](https://github.com/GenerelSchwerz/llama.cpp/wiki/4GB-VRAM-Setup) (upstream benchmarks used a larger RTX 5070 Ti with a VRAM ceiling, unlike this physical 4 GB laptop GPU)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [AtomicChat GGUF model](https://huggingface.co/AtomicChat/LFM2.5-8B-A1B-GGUF)

This is an independent community build and benchmark, not an official upstream release. Upstream code and model weights retain their respective licenses.

If you reproduce this on a GTX 1650 or another low-VRAM GPU, please open an issue with your GPU, CPU, RAM, driver, model filename, launch arguments, prompt/output token counts, timings and relevant logs. Remove personal paths, secrets and private prompts from logs before posting.

Happy experimenting!
