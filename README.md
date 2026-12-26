# CompKV: Compensation-Aware KV Selection for Long-Context LLM Inference

**ICLR 2027** · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Tests](#tests) · [Citation](#citation)

Zhen Huang\*, Ruizhe Yao\*, Danyi Liu\*, Xinrui Chen, Shuwei Li, Siru Zhong, Zijian Cao, Yushan Lai, Mingming Guo, Weijie Zheng†, Haohuan Fu†

\* Equal contribution. † Corresponding authors.

![CompKV at ICLR 2027](assets/compkv.jpeg)

CompKV spends the exact attention budget on KV blocks whose contribution is hard to approximate. During decoding, it estimates each block's attention mass and within-block logit variance from compact key summaries. It normalizes mass separately for each query head, then sums the products of mass and variance across heads sharing a KV head. Selected blocks use exact attention. The remaining blocks contribute through their mean keys and values, with both contributions normalized together.

This repository contains the official CompKV implementation. The paper's [baseline adaptations](#baseline-code-and-adaptations) are documented for comparison. The runnable benchmarks evaluate CompKV only.

| Checkpoint | `--model-profile` | Generation, RULER and LongBench-Pro | Latency |
| --- | --- | --- | --- |
| Llama-3.1-8B-Instruct | `llama31_8b_instruct` | Yes | GPU and CPU offload |
| Qwen3-8B | `qwen3_8b` | Yes | No |
| Qwen3-32B | `qwen3_32b` | Yes | No |

## Installation

Use Linux, Python 3.12, CUDA 12.6 with `nvcc`, and a C++17 compiler with OpenMP. We tested on NVIDIA H100 80 GB GPUs. The latency kernels require compute capability 9.0 or newer and the latency launcher uses `numactl`. Set `CUDA_HOME` to your CUDA toolkit if it is outside the default search path.

Run these commands from the repository root.

```bash
conda create -n compkv python=3.12 -y
conda activate compkv
python -m pip install --upgrade pip "setuptools==81.0.0" wheel
python scripts/install_pytrec.py
python -m pip install -r requirements.txt
python -m pip install --no-deps .
```

`install_pytrec.py` installs the ranking metric dependency for LongBench-Pro. The first inference run compiles the CUDA extension. Set `MAX_JOBS` to limit build parallelism. Replace the model paths below with local Hugging Face checkpoint directories.

## Quick start

[Generate a response](examples/generate.py) with one visible GPU. This example creates a long message to exercise sparse selection without downloading a benchmark.

```bash
export CUDA_VISIBLE_DEVICES=0
{
  printf 'Read the following records and give the destination and time of the last train.\n'
  printf 'Train %d arrives in Paris at noon.\n' {1..150}
  printf 'Train 151 arrives in Lisbon at 6 pm. Which city and time are listed for the last train?\n'
} > prompt.txt
python examples/generate.py \
  --model models/Llama-3.1-8B-Instruct --model-profile llama31_8b_instruct \
  --prompt-file prompt.txt --budget 512 --max-new-tokens 32
```

For a short message, replace `--prompt-file prompt.txt` with `--prompt "Explain KV caching in two sentences."` The example applies the checkpoint's chat template, disables thinking for Qwen3 and uses greedy decoding. It keeps the KV cache on the GPU. Model weights must fit across the visible GPUs.

The first token comes from dense prefill. Subsequent steps select up to 32 blocks at budget 512, including the first block and the two most recent blocks. Each block holds up to 16 tokens. The diagnostic on stderr shows the selected and available block counts at the final step. Short inputs can use all blocks. The default `r=4` counts variance groups.

## Evaluation

### RULER

Prepare the data and run evaluation with the official scorer.

```bash
python scripts/prepare_data.py ruler \
  --model-profile llama31_8b_instruct --model models/Llama-3.1-8B-Instruct \
  --output data/ruler/llama
bash scripts/run_ruler.sh \
  --model-profile llama31_8b_instruct --model models/Llama-3.1-8B-Instruct \
  --data-root data/ruler/llama --ruler-repo external/ruler \
  --budget 256 512 --num-gpus 1 --output-dir results/ruler
```

Defaults are 13 tasks, 500 samples per task, a 32K context limit, greedy decoding and rank 4. Change `--budget` and `--cgf-group-rank` (the number of variance groups r) as needed. For Qwen, prepare data with `qwen3_8b` and its checkpoint; both Qwen models use that data. For Qwen3-32B evaluation, use `qwen3_32b`, its checkpoint, and `--num-gpus 2 --worker-gpu-group-size 2 --headroom-gb 40` on 80 GB GPUs.

The preparation script pins the RULER revision and uses seed 42 with the `meta-llama3` template for Llama and `base` for Qwen. The repository does not bundle the evaluation samples. Differences in source text, sentence splitting or length calibration can change the generated examples even with the same seed. Keep the generated `validation.jsonl` files and reuse them for exact sample comparisons.

### LongBench-Pro

Prepare English samples and the official scorer, then evaluate with Qwen3-Embedding-8B available for the Summary metric.

```bash
python scripts/prepare_data.py longbench-pro --output data/longbench_pro_en.json
bash scripts/run_longbench_pro.sh \
  --model-profile llama31_8b_instruct --model models/Llama-3.1-8B-Instruct \
  --data-path data/longbench_pro_en.json --scorer-root external/longbench_pro \
  --embedding-model-path models/Qwen3-Embedding-8B \
  --num-gpus 1 --output-dir results/longbench
```

Defaults are 625 samples across 8K–128K and three sampling rounds. Use `--buckets` to select lengths; `scripts/combine_longbench.py` merges separate buckets. For Qwen, replace the model profile and checkpoint. A Qwen3-32B example on 80 GB GPUs uses `--num-gpus 4 --worker-gpu-group-size 4 --headroom-gb 60`. Each worker handles one prompt at a time.

### Latency

Measure the single-layer attention module with GPU-resident or CPU-offloaded KV.

```bash
bash scripts/run_latency.sh attention --model models/Llama-3.1-8B-Instruct \
  --residency gpu --output-dir results/latency_gpu
bash scripts/run_latency.sh attention --model models/Llama-3.1-8B-Instruct \
  --residency cpu_offload --output-dir results/latency_offload
```

Measure end-to-end decoding with batch size 1 or static batches of GPU-resident requests.

```bash
bash scripts/run_latency.sh decode --model models/Llama-3.1-8B-Instruct \
  --residency gpu --output-dir results/decode_gpu
bash scripts/run_latency.sh decode --model models/Llama-3.1-8B-Instruct \
  --residency cpu_offload --output-dir results/decode_offload
bash scripts/run_latency.sh decode --model models/Llama-3.1-8B-Instruct \
  --residency gpu --batch-size 1 2 4 8 --output-dir results/decode_batch
```

For a single measurement unit, append `--context 32768 --budget 512 --seed 42 --rounds 1` to a command above and use a fresh output directory.

Pretrained Llama weights process standard-normal input embeddings. Each window prefills the first L−256 positions (L−257 for end-to-end decoding) and decodes 256 steps up to L. Defaults are L = 32K, 64K and 128K, budgets of 256–2,048 tokens (512 for end-to-end decoding), rank 4, seeds 42–44 and five rounds.

| Measurement | Timed work |
| --- | --- |
| Single layer, GPU | Scoring, normalization, Top-K, exact attention, Mean compensation and merge in one CUDA Graph launch. Layers 2–31 are timed. Layers 0–1 use dense attention. |
| Single layer, CPU offload | The same GPU kernels plus current-token update, CPU writeback, summary transfers, CPU gather and page transfers. |
| End-to-end | Complete decoding steps with CompKV in all 32 layers. GPU batches run when batch size times L is at most 262,144. |

The launcher assigns one process per (round, length, seed) to a visible GPU and binds it to eight physical cores and memory on the GPU's NUMA node. Results are arithmetic means across calls or steps. Compare measurements taken on the same machine with the same KV placement.

## Outputs

Results and logs are saved under `--output-dir`. Quality runs write predictions and `analysis.json`. Latency runs write per-process timings under `timing/`, `analysis.json`, `latency.csv` and, for single-layer runs, `memory.csv`. Add `--resume` to the original command to continue a run. To summarize saved latency measurements without a GPU, add `--phase analyze` to the original command.

```bash
python -m benchmarks.latency --model models/Llama-3.1-8B-Instruct --residency gpu --phase analyze \
  --output-dir results/latency_gpu
```

## Tests

Run the correctness tests without model checkpoints or datasets.

```bash
python -m unittest discover -s tests -v
```

The [selection tests](tests/test_compkv.py) compare scores, selected blocks and outputs against a float64 reference. They also check dense equivalence, tie handling and incremental summaries. The [offload test](tests/test_offload.py) compares the two KV placements across page boundaries. Tests skip when the required GPU is unavailable.

## Layout

| Path | Role |
| --- | --- |
| `kv_decode/compkv/` | Selection, block summaries and attention kernels |
| `kv_decode/compkv_offload/` | CPU-offload KV pages, summary transfers and CPU gather |
| `benchmarks/` | Quality evaluation and latency measurement |
| `scripts/` | Installation, data preparation and launchers |
| `examples/` | Single-prompt generation |
| `tests/` | Reference and cross-device correctness checks |

## Baseline code and adaptations

We adapted the official Quest and InfLLM implementations for the paper and reproduced RESA from its description.

| Baseline | Source and adaptations |
| --- | --- |
| Quest | [Official code](https://github.com/mit-han-lab/Quest). Retain min/max key block scoring and sum scores across query heads sharing a KV head to select a common set of blocks. |
| InfLLM | [Official code](https://github.com/thunlp/InfLLM), ported to Triton with 16-token blocks and GQA. Each query head forms a representative from its four keys with the highest cumulative attention weights; block scores are summed within each KV group. Representatives and accumulation use FP32. Keep dense prefill and the model's positional encoding, including YaRN where configured, without InfLLM's distant-position remapping. Quality evaluation keeps historical KV on the GPU. Latency follows the decode-time position remapping of the official implementation. |
| Quest+RESA | Reproduce RESA's residual estimator from the paper and combine it with Quest selection using `lambda=0.25`. Prefill statistics initialize the estimator; selected KV contributions are computed exactly and the remaining contribution is estimated. |

Within each model and benchmark, methods share prompts, model settings, round seeds and official scorers. Quest, InfLLM, Quest+RESA and CompKV use 16-token blocks with one sink block and two recent blocks counted inside the per-step selected-token budget. The latency comparison runs Full, Quest, Quest+RESA, InfLLM and CompKV on the same FlashInfer exact-attention kernel, and each method runs the same GPU kernels with GPU-resident and CPU-offloaded KV.

## Citation

Please cite the [arXiv preprint](https://arxiv.org/abs/2609.26300).

```bibtex
@misc{huang2026compkvcompensationawarekvselection,
  title={CompKV: Compensation-Aware KV Selection for Long-Context LLM Inference},
  author={Zhen Huang and Ruizhe Yao and Danyi Liu and Xinrui Chen and Shuwei Li and Siru Zhong and Zijian Cao and Yushan Lai and Mingming Guo and Weijie Zheng and Haohuan Fu},
  year={2026},
  eprint={2609.26300},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2609.26300},
}
```

## License

Original code is [MIT licensed](LICENSE). Bundled [FlashInfer](https://github.com/flashinfer-ai/flashinfer) headers retain their [Apache-2.0 license](kv_decode/compkv/vendor/LICENSE). The paged sparse-decode headers in `kv_decode/compkv/vendor/include/decode/` are FlashInfer modifications from [Quest](https://github.com/mit-han-lab/Quest) ([MIT license](kv_decode/compkv/vendor/LICENSE.quest)).
