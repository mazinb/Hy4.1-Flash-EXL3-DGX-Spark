# Hy4.1 Flash on one DGX Spark: EXL3 4.0 bpw + DFly2.1 drafter

Recipe for serving Tencent **Hy4.1-flash** on a **single NVIDIA DGX Spark (GB10)** with [TabbyAPI](https://github.com/theroyallab/tabbyAPI) and [ExLlamaV3](https://github.com/turboderp-org/exllamav3) 1.7.6, using the Xylolabs EXL3 4.0 bpw weights plus the DFly2.1 speculative drafter from the Honkware EXL3 repo. It serves an OpenAI-compatible API with a 360,448-token context, a Q8 KV cache, image input, tool calling and reasoning.

This is the one-Spark counterpart to the two-Spark build [chishiki37/Hy4.1-Flash-EXL3-2x-DGX-Spark](https://github.com/chishiki37/Hy4.1-Flash-EXL3-2x-DGX-Spark). No model weights are included here.

## Results

Single stream, concurrency 1, measured with [`bench/hy4_speed_quick.py`](bench/hy4_speed_quick.py): one prose prompt (700 output tokens) and one code prompt (900 output tokens). Decode tok/s = completion tokens / (total time − time to first token).

| Setup | Prose tok/s | Code tok/s |
|---|---:|---:|
| Baseline: vLLM, abliterated Hy4.1 NVFP4, tensor parallel over 2 Sparks | 13.34 | 13.76 |
| Xylolabs EXL3, ExLlamaV3 1.7.5, no drafter, 1 Spark, 262,144 context | 22.35 | 22.21 |
| Xylolabs EXL3, ExLlamaV3 1.7.5, no drafter, 1 Spark (other node), periodic cache-clearing container stopped | 17.2 | 18.3 |
| Xylolabs EXL3 + DFly, ExLlamaV3 1.7.6, dynamic draft length, weights over a network mount | 25.5 | 28.9 |
| **This recipe**: same, weights on local SSD, fixed draft length 3, run 1 | 26.69 | 27.41 |
| **This recipe**: same, weights on local SSD, fixed draft length 3, run 2 | 25.30 | 27.94 |

- Across the two fixed-3 runs the average is about 26.0 tok/s prose and 27.7 tok/s code. Moving from dynamic to a fixed 3-token draft did not change speed much.
- Draft acceptance in the fixed-3 runs was about 27–29% of drafted tokens for prose and 33–34% for code (server log). Acceptance depends heavily on the prompt; agent requests in the same log reached 50–80%.
- An agent request through the OpenAI-compatible API (17,724-token prompt, 60 output tokens) ran at 35.1 tok/s.
- **Load time:** 37.3 s with the weights on the local SSD, versus 862 s (about 14 minutes) when the same directory was read over a network mount.
- Machine-readable copy: [`results/results.json`](results/results.json). More runs may be added later.

Other checks on the running server: the vision modules load and an image request was answered; tool calls are parsed (hy3 tool format); reasoning works, and the chat template accepts `reasoning_effort` of `no_think` or `high` only. A 204,028-token prompt was processed successfully within the 360,448-token context.

## Comparison with the 2 × Spark build

Same model, greedy single stream, concurrency 1, no tools, thinking off (`reasoning_effort: no_think`), measured with the pinned upstream clients ([MiaAI-Lab `describe/bench.py`](https://raw.githubusercontent.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/1035d447827b390a0c5e188dbb744d1b74265940/tools/bench.py) and [TonyD2Wild `bench_decode.py`](https://raw.githubusercontent.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark/2fe0eb57429013c0ccb1c6535339ae61a9e44d9a/bench/bench_decode.py)) against [chishiki37/Hy4.1-Flash-EXL3-2x-DGX-Spark](https://github.com/chishiki37/Hy4.1-Flash-EXL3-2x-DGX-Spark) (custom ExLlamaV3 `a7c9ade` + DFly 4, TP=2, 1,048,576 context). Ours is the recipe here, fixed 3-token DFly draft, 360,448 context. Only runs with no concurrent requests are included. Client TTFT includes ~0.14 s HTTP/SSE overhead; prefill tok/s is prompt tokens / TTFT, not a pure GPU measurement.

| Metric | Ours (1 × GB10) | Reference (2 × GB10) | Ours / theirs |
|---|---:|---:|---:|
| Mia essay decode, median of 3 × 256 tok (tok/s) | 24.83 | 25.08 | 0.99 |
| Mia essay TTFT, median (s) | 0.375 | 0.250 | 1.50 |
| Tony mixed 6 prompts, clean aggregate (tok/s) | 33.60 | 33.20 | 1.01 |
| Tony conventional median (tok/s) | 31.92 | 31.49 | 1.01 |
| Mia prefill 2K, median (tok/s) | 794.8 | 751.2 | 1.06 |
| Mia prefill 8K, median (tok/s) | 925.3 | 1,103.6 | 0.84 |
| Mia prefill 32K, median (tok/s) | 1,041.3 | 1,182.3 | 0.88 |
| Mia prefill TTFT 2K / 8K / 32K, median (s) | 2.51 / 8.52 / 30.19 | 2.65 / 7.14 / 26.58 | — |

- The clean Tony aggregate covers all six prompts by combining uncontended requests from two sessions (prompts 1–2 from one, 3–6 from the other); output lengths differ slightly (2,583 vs 2,602 tokens) because generation is not bit-exact. Restricted same-prompt comparisons: prompts 1–3, 31.83 vs 31.18 tok/s; prompts 3–6, 32.98 vs 32.28 tok/s. The Mia decode median is also from the uncontended session, since a later rerun of that suite overlapped unrelated traffic.
- Short-prompt decode runs on par with two Sparks; tensor parallelism retains an edge on long-prefill throughput (8K/32K), while 2K prefill is slightly faster here.
- Machine-readable numbers: [`results/comparison.json`](results/comparison.json).

## Requirements

- One NVIDIA DGX Spark (GB10, 128 GB unified memory). While serving, about 16 GB of memory was still available.
- About 120 GB of free disk for the model directory: ~82 GB of main weights, the 33 GB Engram n-gram table and the 0.5 GB drafter.
- Keep the model files on local storage. Reading them over the network made startup much slower.
- Python 3.14 environment with PyTorch 2.14.1+cu130 (CUDA 13.0). Tested driver: 580.178.04.

## Pinned versions

| Component | Version |
|---|---|
| Target weights | [Xylolabs/Hy4.1-flash-EXL3-4.0bpw](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw/tree/73c54b9c6972c4c6e07e035775b00ab3e4722913) @ `73c54b9c6972c4c6e07e035775b00ab3e4722913` |
| DFly drafter | [Honkware/Hy4.1-flash-exl3-4.0bpw](https://huggingface.co/Honkware/Hy4.1-flash-exl3-4.0bpw/tree/6525742a91e7f4dbb92d7736f004e955168ff588) `mtp.safetensors` @ `6525742a91e7f4dbb92d7736f004e955168ff588`, SHA-256 `13c87da5f7c38bac536f646c728fcf2e694d30375fc10a29c082f641609edd76` |
| ExLlamaV3 | [a7c9ade](https://github.com/turboderp-org/exllamav3/tree/a7c9ade2940f58281d77a556699ccb3c1bfe8454) (`v1.7.6-2-ga7c9ade`, reports 1.7.6) |
| TabbyAPI | [e3fead4](https://github.com/theroyallab/tabbyAPI/tree/e3fead4f08b309e40693da7ecf071ce48c17bbd4) |

## 1. Install

```bash
mkdir -p ~/projects ~/models
python3 -m venv ~/.venvs/exl3-176
source ~/.venvs/exl3-176/bin/activate

git clone https://github.com/turboderp-org/exllamav3 ~/projects/exllamav3-176
git -C ~/projects/exllamav3-176 checkout a7c9ade2940f58281d77a556699ccb3c1bfe8454
pip install -r ~/projects/exllamav3-176/requirements.txt
pip install --no-build-isolation ~/projects/exllamav3-176

git clone https://github.com/theroyallab/tabbyAPI ~/projects/tabbyAPI-176
git -C ~/projects/tabbyAPI-176 checkout e3fead4f08b309e40693da7ecf071ce48c17bbd4
pip install -r ~/projects/tabbyAPI-176/requirements.txt
```

In our setup ExLlamaV3 is made importable from its source checkout through a `.pth` file in the venv rather than installed as a wheel. Either way works as long as `python -c "import exllamav3"` succeeds inside the venv.

## 2. Download the weights

```bash
hf download Xylolabs/Hy4.1-flash-EXL3-4.0bpw \
  --revision 73c54b9c6972c4c6e07e035775b00ab3e4722913 \
  --local-dir ~/models/hy4-exl3-xylolabs-dfly

hf download Honkware/Hy4.1-flash-exl3-4.0bpw mtp.safetensors \
  --revision 6525742a91e7f4dbb92d7736f004e955168ff588 \
  --local-dir ~/models/honkware-mtp
```

The Xylolabs download includes `ngram_embedding.safetensors` (33 GB), the quantized Engram n-gram table. With `ngram_ram: false` it is read from disk, so keep it on the local SSD.

## 3. Add the DFly drafter

Xylolabs leaves the DFly2.1 drafter out of its checkpoint, but its `config.json` still describes the drafter (`dfly_num_hidden_layers: 5`, `dfly_mtp_fusion: "fuse012"`, logit correction and confidence head settings). Honkware's repo contains the drafter weights as `mtp.safetensors`: 223 tensors under `model.dfly_layers.` (five draft layers, the fuse012 fusion, logit correction, confidence head and final norm), about 506 MB.

[`scripts/add_dfly_drafter.py`](scripts/add_dfly_drafter.py) links `mtp.safetensors` into the model directory and adds those 223 tensor names to `model.safetensors.index.json`:

```bash
python3 scripts/add_dfly_drafter.py ~/models/hy4-exl3-xylolabs-dfly ~/models/honkware-mtp/mtp.safetensors
# or: --copy   to copy the file instead of symlinking it
sha256sum ~/models/hy4-exl3-xylolabs-dfly/mtp.safetensors
```

What changes, compared with the original Xylolabs files:

- `mtp.safetensors` is added to the directory.
- `model.safetensors.index.json` gains 223 entries that map the `model.dfly_layers.*` tensors to `mtp.safetensors`. Nothing else in the map changes, and `metadata.total_size` stays the same.
- `config.json` and `quantization_config.json` are **not** modified. In our deployment these two files, and the index, were re-saved with 2-space instead of 4-space indentation, so their checksums differ from the originals, but the parsed content of `config.json` and `quantization_config.json` is identical to the Xylolabs originals.

ExLlamaV3 finds tensors by scanning every `*.safetensors` file in the model directory, and it enables the Hy4.1 drafter when `model.dfly_layers.final_norm.weight` is present. TabbyAPI then uses it when `draft_model.draft_mode: mtp` is set, and logs `Using main model MTP component for drafting`. The script is idempotent; run on a fresh download it produced an index whose weight map is identical to the one we serve.

Only `mtp.safetensors` is used from the Honkware repo. Its own config and quantization metadata describe a different quantization run and are not copied.

## 4. Configure and start

Copy [`config/tabby-config.yml`](config/tabby-config.yml) to `~/models/tabby-config.yml` and set `model_dir` to your `~/models` path.

```bash
cd ~/projects/tabbyAPI-176
EXL3_GRAPHS=1 EXL3_BC_MLA=1 EXL3_BC_DSA=1 \
  ~/.venvs/exl3-176/bin/python main.py --config ~/models/tabby-config.yml
```

Or install [`systemd/tabby-hy41.service`](systemd/tabby-hy41.service) as a user service (`~/.config/systemd/user/`), adjust the paths, then `systemctl --user enable --now tabby-hy41`.

Key settings:

| Setting | Value | Why |
|---|---|---|
| `max_seq_len`, `cache_size` | 360448 | Context we run with on one Spark |
| `cache_mode` | Q8 | Fits the long context in memory |
| `ngram_ram` | false | Keeps the 33 GB Engram table on SSD |
| `vision` | true | Image input |
| `tool_format`, `reasoning` | auto, true | Tool calls and reasoning parsing |
| `draft_mode` | mtp | Use the in-model DFly drafter |
| `draft_num_tokens` | 3 | Fixed 3 draft tokens per step |
| `dynamic_draft` | false | Do not vary the draft length |

`EXL3_GRAPHS=1`, `EXL3_BC_MLA=1` and `EXL3_BC_DSA=1` keep CUDA graph capture and the graph-captured MLA/DSA decode paths enabled. These are already the defaults on CUDA. The logs do not confirm whether graphs were actually used, so we do not claim a measured graph speedup.

The sample config listens on `0.0.0.0:8000` with authentication disabled, as in our private-network setup. Enable authentication before exposing the port.

Check it:

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"hy4.1-flash","messages":[{"role":"user","content":"What is 17 times 23?"}],"max_tokens":200,"chat_template_kwargs":{"reasoning_effort":"no_think"}}'
python3 bench/hy4_speed_quick.py http://127.0.0.1:8000 my-run
```

## Notes

- On the Spark we used, a periodic container that cleared the page cache was stopped before the later measurements. Page-cache clearing can slow reads of the SSD-backed n-gram table.
- Output length is limited by the remaining context: 360,448 tokens minus the prompt.
- Speeds vary between runs and depend on the prompt, as the two fixed-3 runs show.

## License and attribution

The scripts and configuration here are provided as-is for reproduction. The model weights are not redistributed; they remain under the Tencent Hy license and the terms on the Xylolabs and Honkware model pages. TabbyAPI and ExLlamaV3 are separate projects with their own licenses.
