# Train a Speculator

This tutorial walks you through training a speculator model end to end, from raw data to a checkpoint served in vLLM. It covers **Eagle-3**, **P-EAGLE**, **DFlash**, **DFlash2**, **DSpark**, and **MTP**, in both online and offline training modes.

> ⚠️ **Warning: P-EAGLE is deprecated**
>
> P-EAGLE training is scheduled for removal in Speculators 0.11. Selecting it emits a `FutureWarning`.

Pick an algorithm and a training mode below; the rest of the walkthrough is the same for every combination. The examples use `Qwen/Qwen3-8B` as the target model -- except for MTP, which needs a verifier with native MTP layers and so uses `Qwen/Qwen3.5-9B`. The process is the same for other models.

## Choose Your Setup

### 1. Pick an algorithm

All six are lossless: they produce output from the same distribution as the target model. See the [Decision Guide](../algorithms/decision_guide.md) if you're unsure.

/// tab | Eagle-3

Predicts draft tokens autoregressively. The most mature option; start here if unsure. ([details](../algorithms/eagle3.md))

///

/// tab | P-EAGLE

Extends Eagle-3 with parallel multi-token prediction across depths, using COD sampling. ([details](../algorithms/peagle.md))

///

/// tab | DFlash

Predicts a whole block in one forward pass using anchored block diffusion. ([details](../algorithms/dflash.md))

///

/// tab | DFlash2

DFlash plus local dynamic convolutions and a candidate selector. The public training objective is not available, so the current implementation is experimental. ([details](../algorithms/dflash2.md))

///

/// tab | DSpark

DFlash plus a Markov logit-bias head and a per-position confidence head. ([details](../algorithms/dspark.md))

///

/// tab | MTP

Finetunes the verifier's own multi-token prediction head instead of training a draft from scratch. Needs a verifier with native MTP layers. ([details](../algorithms/mtp.md))

///

### 2. Pick a training mode

The mode controls only where the verifier's hidden states come from. The pipeline is otherwise identical.

/// tab | Online

Hidden states are generated on demand from a live vLLM server, then discarded. Use when you have GPUs to spare for vLLM alongside training and don't want the disk cost.

///

/// tab | Offline

Hidden states are pre-generated to disk, then read back. Use when GPU resources are limited, so you can give them all to generation and then all to training. Needs substantial disk space.

///

## Step 0: Setup Your Environment

This tutorial drives the pipeline through CLI commands (`speculators prepare-data`, `speculators train`, and so on). Start by cloning the repo -- every command below is run from its root:

```bash
git clone https://github.com/vllm-project/speculators.git
cd speculators
```

Then create two virtual environments (recommended to keep separate so dependencies don't conflict):

```bash
# Speculators venv (for data prep and training)
uv venv speculators_venv
source speculators_venv/bin/activate
uv pip install -e .
```

```bash
# vLLM venv (for serving the target model)
uv venv vllm_venv
source vllm_venv/bin/activate
uv pip install "vllm>=0.27.1"
```

Note: if you are using an experiment tracker (e.g. trackio, wandb, tensorboard, mlflow), install it in the speculators venv manually.

**Prerequisites:**

- Python 3.11+
- One or more accelerators (NVIDIA GPU, AMD GPU, or Ascend NPU)
- For offline mode, disk space for the cached hidden states -- see [Estimating Disk Space](#estimating-disk-space-requirements)
- For MTP, a verifier with native MTP layers (e.g. `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-0.8B`)

## Step 1: Prepare Your Data

Speculator training data must contain responses produced by the target model. You can create it with [Response Regeneration](response_regeneration.md) or supply on-policy data from your own generation pipeline.

Response Regeneration writes speculator-format rows containing `input_ids` and `loss_mask`, which `speculators prepare-data` can use directly:

```bash
# in speculators venv
speculators prepare-data \
  --model Qwen/Qwen3-8B \
  --data ./target_responses.jsonl \
  --output ./output \
  --max-samples 5000 \
  --seq-length 8192 \
  --no-skip-token-freq
```

If your generation pipeline saves natural-language conversations instead, start the target model's vLLM server as described in Step 2, then use its render endpoint to convert those responses into speculator format:

Set the rendering server's `--max-model-len` above `--seq-length` (for example, at least `8193` for the `8192`-token preparation below) so vLLM has room for an output token. If this is too large for the model or available memory, lower `--seq-length` instead.

```bash
speculators prepare-data \
  --model Qwen/Qwen3-8B \
  --data ./on_policy_conversations.jsonl \
  --render-endpoint http://localhost:8000 \
  --output ./output \
  --max-samples 5000 \
  --seq-length 8192 \
  --no-skip-token-freq
```

The render endpoint applies the serving chat template, tokenizes each turn, and derives its loss mask. It does not generate responses or make a dataset on-policy, so the assistant responses must already come from the same target model and generation configuration used for training.

**Parameters explained:**

- `--model` - The target model you want to accelerate
- `--data` - On-policy target-model data, either natural-language `conversations` or speculator-format `input_ids` and `loss_mask`. Can be supplied multiple times to combine datasets.
- `--render-endpoint` - Target model's vLLM base URL; required only for natural-language conversations.
- `--output` - Where to save preprocessed data
- `--max-samples` - Limit samples (optional, good for testing/getting started)
- `--seq-length` - Maximum sequence length
- `--no-skip-token-freq` - Write `token_freq.pt`, which `speculators train --draft-vocab-size` needs to build the reduced draft vocab. Omit it if you train with the full verifier vocabulary.

**Expected output:**

```
output/
├── data-00000-of-00002.arrow    #  ⎤
├── data-00001-of-00002.arrow    #  | Processed dataset on disk
├── dataset_info.json            #  |
├── state.json                   #  ⎦
└── token_freq.pt                # Token frequencies for vocab mapping
```

**Time:** ~15 seconds to ~2 minutes for 5K samples, depending on dataset and tokenizer.

**Note:** This step sets up the dataset used to train your model and is the same for every algorithm and mode. It's important that any data configuration choices are made at this stage. For example, limiting the data sample length, filtering out samples with limited assistant response tokens, handling multi-turn conversation responses, etc. For more information please see the [prepare-data CLI reference](/cli/prepare_data.md).

## Step 2: Launch vLLM Server

During training, the drafter model takes internal hidden states from the verifier model as input. We use vLLM to serve the verifier and extract these hidden states. The `launch_vllm.py` script is a lightweight wrapper that sets up the right CLI arguments for vLLM to enable hidden state extraction.

```bash
# in vLLM venv

# Single GPU
python scripts/launch_vllm.py Qwen/Qwen3-8B

# Multiple GPUs with data parallelism (recommended)
CUDA_VISIBLE_DEVICES=0,1 python scripts/launch_vllm.py \
  Qwen/Qwen3-8B -- --data-parallel-size 2 --port 8000

# For a 70B model - combine tensor parallelism and data parallelism
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python scripts/launch_vllm.py \
  meta-llama/Llama-3.3-70B-Instruct \
  -- --tensor-parallel-size 4 --data-parallel-size 2 --port 8000

# For MTP - capture only the verifier's final layer (Qwen3.5-9B has 32)
CUDA_VISIBLE_DEVICES=0 python scripts/launch_vllm.py Qwen/Qwen3.5-9B \
  --target-layer-ids 32 \
  -- --port 8000
```

/// admonition | Multi-node? type: tip

If the target model doesn't fit on a single node, or you want extraction and training on separate machines, see [Multi-Node Training](multi_node_training.md) for how to use the Mooncake backend to stream hidden states across nodes.

///

**The `--` separator:** Anything after `--` is passed directly to vLLM. Common options:

- `--data-parallel-size 4` - Use 4 data parallel instances
- `--tensor-parallel-size 2` - Group GPUs in pairs for tensor parallelism
- `--port 8000` - Specify port (default: 8000)
- `--gpu-memory-utilization 0.9` - GPU memory to use

**Wait for server to start:**

```
INFO:     Started server process [2140110]
INFO:     Waiting for application startup.
INFO:     Application startup complete
```

**Note:** This stage is also when you decide which layer ids to extract from vLLM. If you don't pass `--target-layer-ids`, this script uses sensible defaults. If you do pass custom layers, you must also pass the matching auxiliary layers to the training script. For more information on usage, please see the [launch_vllm.py cli reference](/cli/launch_vllm.md).

## Step 3: Get Hidden States

/// tab | Online

Nothing to do here -- training generates hidden states on demand from the live vLLM server and discards them after use. Leave vLLM running and continue to Step 4.

///

/// tab | Offline

Use `speculators generate-offline-data` to pre-generate all hidden states before training starts:

```bash
# in speculators venv
speculators generate-offline-data \
  --preprocessed-data ./output \
  --endpoint http://localhost:8000/v1 \
  --output ./output/hidden_states \
  --max-samples 5000 \
  --concurrency 32 \
  --validate-outputs
```

**Key parameters:**

- `--preprocessed-data` - Path to prepared data from Step 1
- `--endpoint` - vLLM server URL
- `--output` - Where to save hidden states
- `--max-samples` - Number of samples to generate
- `--concurrency` - Parallel requests to vLLM during data generation
- `--validate-outputs` - Verify file integrity (recommended)

**Expected output:**

```
output/hidden_states/
├── hs_0.safetensors             #  ⎤
├── hs_1.safetensors             #  |
├── hs_2.safetensors             #  | Cached hidden states (one per sample)
├── ...                          #  |
└── hs_4999.safetensors          #  ⎦
```

**Optimizing generation speed:**

```bash
# Increase concurrency -- controls concurrent requests to vLLM as well as
# concurrent disk writes
--concurrency 64

# Use more GPUs
python scripts/launch_vllm.py model -- --data-parallel-size 8
```

If you have access to multiple machines, each with its own vLLM server, you can split the dataset across them with `--world-size` and `--rank`. Each node generates a contiguous, non-overlapping chunk of the data into a shared (or later merged) output directory:

```bash
# On node 0
speculators generate-offline-data \
  --preprocessed-data ./output --output ./output/hidden_states \
  --max-samples 5000 --world-size 2 --rank 0

# On node 1
speculators generate-offline-data \
  --preprocessed-data ./output --output ./output/hidden_states \
  --max-samples 5000 --world-size 2 --rank 1
```

**Skipping validation:** validation loads every generated output file and confirms that the token ids match the sent request and the hidden states length matches expectation. This is generally not required but is a good sanity check. Omit `--validate-outputs` to skip it.

**Resuming interrupted generation:** ensure the vLLM server is running and rerun the same command. The script automatically detects existing `hs_*.safetensors` files and skips them, continuing where you left off.

**Then stop the vLLM server** -- you don't need it running during offline training:

```bash
# Press Ctrl+C in the vLLM terminal
```

**Note:** For more information on usage, please see the [generate-offline-data cli reference](/cli/data_generation_offline.md).

///

## Step 4: Train

//// tab | Online

Wait for vLLM to finish launching. In a **separate terminal** on the same node, start training. Hidden states stream from the live vLLM server and are discarded after use. vLLM must stay up for the whole run.

The commands below assume a four-GPU node: vLLM holds GPUs 0-1 from Step 2, so training takes 2-3. Adjust `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` to your machine

/// tab | Eagle-3

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node 2 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate
```

///

/// tab | P-EAGLE

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node 2 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type peagle \
  --num-layers 4 \
  --num-depths 4 \
  --no-norm-before-residual \
  --scheduler-type cosine \
  --lr 6e-4 \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate
```

///

/// tab | DFlash

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node 2 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type dflash \
  --num-layers 5 \
  --lr 3e-4 \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate
```

///

/// tab | DFlash2

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node 2 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type dflash2 \
  --num-layers 5 \
  --lr 3e-4 \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate
```

///

/// tab | DSpark

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node 2 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type dspark \
  --num-layers 5 \
  --lr 3e-4 \
  --loss-fn '{"ce": 0.1, "tv": 0.9}' \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate
```

///

/// tab | MTP

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=2,3 torchrun --standalone --nproc_per_node 2 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3.5-9B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --epochs 3 \
  --total-seq-len 8192 \
  --speculator-type mtp \
  --target-layer-ids 32 \
  --vllm-endpoint http://localhost:8000/v1 \
  --on-missing generate
```

Then stitch the finetuned MTP weights back into the verifier checkpoint. This produces a self-contained checkpoint deployable on vLLM with native MTP speculative decoding:

```bash
speculators stitch-mtp \
  ./output/checkpoints/checkpoint_best \
  Qwen/Qwen3.5-9B \
  --output-path ./output/stitched
```

///

**Flags specific to online mode:**

- `--vllm-endpoint` - vLLM server URL (localhost endpoint where vLLM is served)
- `--on-missing generate` - Generate hidden states on-the-fly

////

//// tab | Offline

Reads the hidden states cached in Step 3. vLLM is not needed during training.

The commands below assume a four-GPU node: since vLLM is no longer needed once data generation is complete, we can use all gpus for training. Adjust `CUDA_VISIBLE_DEVICES` and `--nproc_per_node` to your machine

/// tab | Eagle-3

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --hidden-states-path ./output/hidden_states \
  --on-missing raise
```

///

/// tab | P-EAGLE

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type peagle \
  --num-layers 4 \
  --num-depths 4 \
  --no-norm-before-residual \
  --scheduler-type cosine \
  --lr 6e-4 \
  --hidden-states-path ./output/hidden_states \
  --on-missing raise
```

///

/// tab | DFlash

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type dflash \
  --num-layers 5 \
  --lr 3e-4 \
  --hidden-states-path ./output/hidden_states \
  --on-missing raise
```

///

/// tab | DFlash2

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type dflash2 \
  --num-layers 5 \
  --lr 3e-4 \
  --hidden-states-path ./output/hidden_states \
  --on-missing raise
```

///

/// tab | DSpark

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3-8B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --draft-vocab-size 32000 \
  --epochs 5 \
  --total-seq-len 8192 \
  --speculator-type dspark \
  --num-layers 5 \
  --lr 3e-4 \
  --loss-fn '{"ce": 0.1, "tv": 0.9}' \
  --hidden-states-path ./output/hidden_states \
  --on-missing raise
```

///

/// tab | MTP

```bash
# in speculators venv
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node 4 \
  -m speculators.train \
  --verifier-name-or-path Qwen/Qwen3.5-9B \
  --data-path ./output \
  --save-path ./output/checkpoints \
  --epochs 3 \
  --total-seq-len 8192 \
  --speculator-type mtp \
  --target-layer-ids 32 \
  --hidden-states-path ./output/hidden_states \
  --on-missing raise
```

Then stitch the finetuned MTP weights back into the verifier checkpoint. This produces a self-contained checkpoint deployable on vLLM with native MTP speculative decoding:

```bash
speculators stitch-mtp \
  ./output/checkpoints/checkpoint_best \
  Qwen/Qwen3.5-9B \
  --output-path ./output/stitched
```

///

**Flags specific to offline mode:**

- `--hidden-states-path` - Points to the hidden states cached in Step 3
- `--on-missing raise` - Fail if any hidden states are missing (recommended). Alternatives are `skip` and `warn`, which both skip the missing sample, with the latter raising a warning.

////

**Shared parameters:**

- `--draft-vocab-size 32000` - Reduced vocabulary size. MTP omits it and uses the full verifier vocabulary.
- `--epochs` - Number of training epochs (the default is 20)
- `--total-seq-len 8192` - Maximum sequence length for training

**Single GPU:** drop the `torchrun` wrapper and call `speculators train` directly with the same arguments.

**Note:** There are a lot of configuration options available at this stage. We've attempted to set sensible defaults but please see the [train cli reference](/cli/train.md) to see all available options.

## Ulysses sequence parallelism

Ulysses splits the packed verifier context and draft blocks across devices in each sequence-parallel (SP) group. Attention exchanges sequence shards for head shards and exchanges the output back. Each SP group trains on one logical packed batch. The data-parallel degree is `world_size / sp_size`. With `--fsdp-shard`, model state is sharded across that data-parallel dimension.

| Devices | `--sp-size` | DP degree | Use case                                                                                     |
| ------- | ----------- | --------- | -------------------------------------------------------------------------------------------- |
| 1       | 1           | 1         | Single-device baseline                                                                       |
| 2       | 2           | 1         | DSpark SP smoke test and memory comparison                                                   |
| 4       | 2           | 2         | SP with two data replicas. Add `--fsdp-shard` to shard the model state across each DP group. |

Launch with `torchrun` and `--draft-attn-impl simple_flex_attention`. The SP degree must divide the world size, `--total-seq-len`, and the draft's query head count. KV heads must either divide the SP degree or be divisible by it. DSpark and DFlash also require `--max-anchors` to be divisible by the SP degree. See the [training CLI reference](../../cli/train.md#distributed-training-arguments).

### Validate DSpark on Ascend

Use Linux with compatible PyTorch, TorchNPU, and CANN versions. Run this preflight in the same environment you will use for training.

```bash
npu-smi info
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__); print("Visible NPUs:", torch.npu.device_count()); assert torch.npu.is_available() and torch.npu.device_count() >= 2'
```

Run the synthetic BF16 tests from the repository root. These tests need neither a verifier server nor prepared data.

```bash
# Two NPUs: BF16 Trainer parity and the 32K peak-memory comparison
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -sv tests/integration/test_dspark_sp_training.py -k 'fused_attention or long_context'

# Four NPUs: SP=2 and DP=2, including DDP, FSDP, and checkpoint save/load
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m pytest -sv tests/integration/test_dspark_sp_training.py -k 'dp_ddp or dp_fsdp'
```

The four-device cases also exercise fused loss and require a working Ascend Triton installation. Look for **2 passed** in each command. A skipped case means the required hardware or software was unavailable. The test compares losses, acceptance metrics, and parameter updates against SP=1. At 32K, it prints the maximum allocator peak across ranks and requires the SP=2 peak to be lower.

### Train with precomputed verifier hidden states

Prepare the dataset and capture verifier hidden states before running this comparison. `DATA_PATH` points at the prepared dataset. By default, the trainer reads the hidden-state files from `$DATA_PATH/hidden_states`. Use the same verifier and auxiliary layer IDs as the capture run. If you used explicit layer IDs, pass the same values with `--target-layer-ids` in all three commands below.

Set the paths and run the following in Bash. Start at 8K to check the training loop, then export `SEQ_LEN=32768` and repeat with fresh output directories to test 32K. Keep the same seed, data, attention backend, anchor budget, and gradient accumulation in both runs.

```bash
VERIFIER=/path/to/verifier
DATA_PATH=/path/to/prepared-data
SEQ_LEN=${SEQ_LEN:-8192}
RUN_ROOT="./runs/dspark-npu-${SEQ_LEN}"

train_args=(
  --speculator-type dspark
  --verifier-name-or-path "$VERIFIER"
  --data-path "$DATA_PATH"
  --total-seq-len "$SEQ_LEN"
  --max-anchors 512
  --draft-attn-impl simple_flex_attention
  --hidden-states-dtype bfloat16
  --gradient-checkpointing
  --gradient-accumulation-steps 2
  --loss-fn kl_div
  --loss-implementation eager
  --optimizer-implementation eager
  --seed 42
  --log-freq 1
  --max-steps 5
  --no-resume-from-checkpoint
)

ASCEND_RT_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 \
  -m speculators.train "${train_args[@]}" --sp-size 1 \
  --on-missing raise --save-path "$RUN_ROOT/sp1"

ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m speculators.train "${train_args[@]}" --sp-size 2 \
  --on-missing raise --save-path "$RUN_ROOT/sp2"

# Optional: four devices, two SP groups, and FSDP across the DP dimension
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
  -m speculators.train "${train_args[@]}" --sp-size 2 --fsdp-shard \
  --on-missing raise --save-path "$RUN_ROOT/sp2-dp2-fsdp"
```

The one- and two-device runs both have DP=1, so their samplers use the same packing. Use at least ten packed training microbatches for five updates with `--gradient-accumulation-steps 2`. Check that both finish the five optimizer updates with finite losses. After the first update, compare `profile/peak_allocated_mb` and `profile/step_ms` at matching steps. The training log reports rank 0's allocator peak in MiB. Use the synthetic test's all-rank maximum and the device readings from `npu-smi info` when checking for allocator-external HCCL memory or a higher peak on another rank.

On Ascend, the packed attention path uses fused attention for supported shapes and recomputes bounded query tiles in backward for other shapes. At 32K, DSpark's context plus draft blocks exceeds this implementation's fused KV-length limit and uses the tiled path. SP reduces context and drafter activations. Every rank still retains the verifier's final hidden states for building anchor targets.

### Train with an online verifier

Start the verifier on its serving devices as described in [Step 2](#step-2-launch-vllm-server). When running `scripts/launch_vllm.py train`, pass `--provenance-dir "$RUN_ROOT/sp2-online"` and use the same auxiliary layer IDs on server and trainer. Configure the server's hidden-state transfer so the training SP leaders can reach its outputs. For a file backend, this means a shared or otherwise reachable path.

Reuse the Bash variables from the offline example and select the online source:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m speculators.train "${train_args[@]}" --sp-size 2 \
  --on-missing generate --vllm-endpoint http://verifier-host:8000/v1 \
  --save-path "$RUN_ROOT/sp2-online"
```

One leader per SP group requests a batch from the verifier and sends the activation shards and shared metadata to the other ranks. Use the offline runs for memory and step-time comparisons so verifier latency does not affect the results.

### Resume and diagnose failures

- For a mid-epoch resume, keep the data-parallel degree and gradient accumulation unchanged. Remove `--no-resume-from-checkpoint` and point `--save-path` at the existing run directory. If the DP size changed or the checkpoint lacks that metadata, resume from an end-of-epoch checkpoint.
- If SP=1 runs out of memory at 32K, record the failure and repeat both runs at a shorter common length for a numeric peak comparison. Keep the 32K SP=2 result as a separate capacity check.
- If HCCL initialization fails, confirm that both ranks see different NPUs and use the same software stack and device visibility. Run the synthetic two-device test before debugging verifier data.
- If the trainer raises a packed-batch mismatch, verify that offline files are shared and stable across the SP ranks. For online errors, inspect the verifier and training leader logs first.
- Archive the training log, `run.yaml`, `train_command.txt`, and `speculators.patch` with the measured peaks and checkpoint. Keep the verifier launch provenance with any online run.

## Step 5: Inspect Checkpoints

After training, your checkpoints directory contains:

```
checkpoints/
├── 0/                          # Epoch 0
│   ├── config.json             #   Model architecture config
│   ├── model.safetensors       #   Model weights
│   ├── optimizer_state_dict.pt #   ⎤ Training state for
│   └── scheduler_state_dict.pt #   ⎦ resuming training
├── 1/                          # Epoch 1
├── ...
├── 4/                          # Epoch 4 (final)
└── checkpoint_best -> 4/       # Symlink to lowest val loss checkpoint
```

Each checkpoint is a complete, self-contained speculator model ready for deployment in vLLM. The checkpoints also contain optimizer and learning rate scheduler states for resume training.

## Step 6: Test Your Model

### Quick Test with vLLM

Stop the training vLLM server (Ctrl+C), then serve your speculator:

```bash
# in vllm venv
vllm serve ./output/checkpoints/checkpoint_best --port 8000
```

That single argument is enough because the checkpoint is self-describing: vLLM reads the `speculators_config` from its `config.json`, loads the verifier named there, and enables speculative decoding. To override the defaults -- a different `num_speculative_tokens`, or pairing the speculator with a quantized verifier -- use the long form in [Serve in vLLM](serve_vllm.md).

MTP is served differently. Its weights live inside the verifier rather than in a standalone draft model, so serve the stitched checkpoint from Step 4 and enable its native MTP head:

```bash
# in vllm venv
vllm serve ./output/stitched \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --no-enable-chunked-prefill \
  --port 8000
```

### Chat with the served model

While the model is served, in a separate window run:

```bash
# in vllm venv
vllm chat --url http://localhost:8000/v1
```

### Verify Speculative Decoding

Check vLLM logs for speculative decoding metrics.

## Expected Results

These are sanity-check runs, not production numbers. With just 5K samples, model performance will be limited, so the point is to verify that the pipeline works and the model is learning. For production quality, train on significantly more data. Reference numbers are published for DFlash and P-EAGLE so far; as a rough guide, most methods reach around 40% first-token acceptance rate on similar data.

### DFlash

5K ShareGPT samples, 5 epochs, Qwen3-8B, measured on MT-Bench (80 prompts, 2048 max output tokens):

| Metric            | Value        |
| ----------------- | ------------ |
| Acceptance rate   | 5.90%        |
| Acceptance length | 1.47         |
| Output throughput | 129.41 tok/s |

### P-EAGLE

5K ShareGPT samples, 5 epochs, Qwen3-8B, measured on SpecBench (80 prompts, 256 output tokens):

| Metric            | Value  |
| ----------------- | ------ |
| Acceptance rate   | 13.35% |
| Acceptance length | 1.53   |

Per-position acceptance:

| Position | Acceptance |
| -------- | ---------- |
| 0        | 40.84%     |
| 1        | 10.84%     |
| 2        | 1.58%      |
| 3        | 0.15%      |

> **Note:** these numbers were measured with `--total-seq-len 4096`, not the 8192 used throughout this tutorial.

## Estimating Disk Space Requirements

Only relevant for offline mode.

```python
# For Llama-3.1-8B:
# avg_seq_len × num_layers × hidden_size × dtype_bytes
# 8192 × 4 × 4096 × 2 = ~268 MB per sample

# For 50K samples: ~13 TB
# For 10K samples: ~2.6 TB
# For 1K samples: ~260 GB
```

## Common Issues & Solutions

### Issue: Out of Memory (Training)

**Error:**

```
torch.cuda.OutOfMemoryError
```

**Solutions:**

```bash
# Reduce sequence length
speculators train --total-seq-len 4096 ...

# Consider different model configurations
# e.g. fewer draft layers, or fewer depths for P-EAGLE
speculators train --num-layers 1
speculators train --num-layers 2 --num-depths 2
```

### Issue: Out of Memory (vLLM)

**Error:**

```
vLLM: CUDA out of memory
```

**Solutions:**

```bash
# Increase GPU memory utilization
python scripts/launch_vllm.py model -- --gpu-memory-utilization 0.95

# Reduce max model length
python scripts/launch_vllm.py model -- --max-model-len 4096

# Use more GPUs
python scripts/launch_vllm.py model -- --tensor-parallel-size 2
```

### Issue: Training Loss Not Decreasing

**Symptoms:** Loss plateaus or increases

**Solutions:**

1. **Lower learning rate:**

   ```bash
   --lr 1e-5  # Try lower LR
   ```

2. **Check data quality:**

   ```bash
   # Verify preprocessing succeeded
   ls -lh ./output/
   ```

3. **Increase training time:**

   ```bash
   --epochs 20  # Train longer
   ```

### Issue: Inconsistent training utilization

**Symptoms:** Training logs are bursty, and GPU utilization/power draw is inconsistent for the training process. Applies to online mode.

**Solutions:**

1. **Redistribute GPUs between training and datagen processes:** If possible, increase the number of GPUs assigned to vLLM datagen (i.e. the `launch_vllm.py` step) and reduce the number used during training. Inconsistent training performance typically means the training process is stuck waiting for new data samples to be generated.

2. **Consider switching to offline mode:** Offline pre-generates the hidden states for all samples and caches them on disk, so training just loads them directly. If GPU resources are limited, this can be a better approach as it lets you assign all GPUs to data generation and then all to training.

## Ready-to-Run Scripts

Each of these runs the full pipeline end to end:

- [`eagle3_qwen3_8b_ultrachat_online_5k.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/eagle3_qwen3_8b_ultrachat_online_5k.sh) -- Eagle-3, online
- [`eagle3_llama3_8b_ultrachat_offline_5k.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/eagle3_llama3_8b_ultrachat_offline_5k.sh) -- Eagle-3, offline
- [`dflash_qwen3_8b_ultrachat_online_5k.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/dflash_qwen3_8b_ultrachat_online_5k.sh) -- DFlash, online
- [`dflash_qwen3_8b_ultrachat_online_5k_bestpractices.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/dflash_qwen3_8b_ultrachat_online_5k_bestpractices.sh) -- DFlash, online, with the [best-practices recipe](https://github.com/vllm-project/speculators/issues/979) (D-PACE, block_size=16)
- [`dflash2_qwen3_8b_ultrachat_online_5k.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/dflash2_qwen3_8b_ultrachat_online_5k.sh) -- DFlash2, online
- [`dspark_qwen3_0_6b_sharegpt_online.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/dspark_qwen3_0_6b_sharegpt_online.sh) -- DSpark, online (targets Qwen3-0.6B)
- [`mtp_qwen3_5_9b_gsm8k_online.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/mtp_qwen3_5_9b_gsm8k_online.sh) -- MTP, online

## Next Steps

After training your model:

1. **Evaluate performance** - See [Evaluating Performance](evaluating_performance.md)
2. **Deploy to production** - See [Serve in vLLM](serve_vllm.md)
3. **Fine-tune further** - Use `--from-pretrained ./output/checkpoints/checkpoint_best` to continue training
4. **Upload to HuggingFace** - Share your model with the community
