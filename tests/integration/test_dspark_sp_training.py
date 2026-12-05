"""Exercise DSpark's BF16 Trainer and peak allocator memory on two Ascend devices."""

import gc
import os
import subprocess
import sys
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.utils.data import DataLoader
from transformers import Qwen3Config

from speculators.losses import resolve_loss_config
from speculators.models.dspark import DSparkDraftModel, DSparkSpeculatorConfig
from speculators.train.checkpointer import DistributedCheckpointer
from speculators.train.dataloader import SharedOnlineDataLoader
from speculators.train.distributed import (
    _init_sp_process_groups,
    get_dp_rank,
    get_dp_size,
    get_rank,
    get_sp_rank,
    get_world_size,
    maybe_destroy_distributed,
    maybe_setup_distributed,
)
from speculators.train.trainer import Trainer, TrainerConfig

_NPU_COUNT = 2
_LONG_CONTEXT = 32768
_CONTEXT_LAYERS = 8
_HIDDEN_SIZE = 128


@pytest.mark.parametrize(
    ("seq_len", "world_size", "fsdp", "fused", "sample_from_anchor"),
    [
        (256, 2, False, False, True),
        (_LONG_CONTEXT, 2, False, False, True),
        (256, 4, False, True, False),
        (256, 4, True, True, True),
    ],
    ids=["fused_attention", "long_context", "dp_ddp_fused_loss", "dp_fsdp_fused_loss"],
)
def test_dspark_ulysses_bf16_trainer_on_npus(
    tmp_path, seq_len, world_size, fsdp, fused, sample_from_anchor
):
    pytest.importorskip("torch_npu")
    npu = torch.get_device_module("npu")
    if not npu.is_available() or npu.device_count() < world_size:
        pytest.skip(f"requires {world_size} Ascend NPUs")
    if fused:
        pytest.importorskip("triton")
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world_size}",
            "--module",
            "tests.integration.test_dspark_sp_training",
            str(seq_len),
            str(tmp_path),
            str(int(fsdp)),
            str(int(fused)),
            str(int(sample_from_anchor)),
        ],
        check=True,
        timeout=900,
    )


def _build_model(sample_from_anchor):
    config = DSparkSpeculatorConfig(
        transformer_layer_config=Qwen3Config(
            hidden_size=_HIDDEN_SIZE,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            vocab_size=128,
            _attn_implementation="simple_flex_attention",  # type: ignore[call-arg]
        ),
        draft_vocab_size=128,
        block_size=4,
        mask_token_id=0,
        aux_hidden_state_layer_ids=list(range(_CONTEXT_LAYERS)),
        sample_from_anchor=sample_from_anchor,
        markov_rank=8,
        enable_confidence_head=True,
    )
    model = DSparkDraftModel(config)
    torch.manual_seed(31)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.fill_(1)
            else:
                parameter.normal_(0, 0.02)
    return model


def _batches(seq_len, replica, *, pad_second):
    generator = torch.Generator().manual_seed(19 + replica)
    positions = torch.arange(seq_len)[None, :]
    context = torch.randn(
        1,
        seq_len,
        _CONTEXT_LAYERS * _HIDDEN_SIZE,
        generator=generator,
        dtype=torch.bfloat16,
    )
    targets = torch.randn(
        1,
        seq_len,
        _HIDDEN_SIZE,
        generator=generator,
        dtype=torch.bfloat16,
    )
    return [
        {
            "hidden_states": context,
            "verifier_last_hidden_states": targets,
            "input_ids": (positions + shift) % 128,
            "loss_mask": (
                torch.zeros_like(positions, dtype=torch.bool)
                if pad_second and shift == 1
                else (positions % (5 + shift)) != 0
            ),
            "document_ids": positions // (seq_len // 2),
            "position_ids": positions % (seq_len // 2),
            "error_records": 0,
        }
        for shift in (0, 1)
    ]


def _train_update(initial_model, seq_len, save_path, sp_size, *, fsdp, fused):
    _init_sp_process_groups(get_rank(), get_world_size(), sp_size)
    # Give each logical DP replica different data while keeping SP=1 and
    # SP=2 comparisons equal in their weighting across the two replica sets.
    replica = get_dp_rank() // (get_dp_size() // (get_world_size() // _NPU_COUNT))
    batches = _batches(seq_len, replica, pad_second=fused)
    # Use the real leader transfer in the SP arm, with deterministic synthetic data.
    loader_cls = SharedOnlineDataLoader if sp_size > 1 else DataLoader

    class BatchSource:
        def __len__(self):
            return len(batches)

        def __getitem__(self, index):
            if sp_size > 1 and get_sp_rank() != 0:
                raise AssertionError("Only the leader may load shared data")
            return dict(batches[index])

    model = deepcopy(initial_model)
    trainer = Trainer(
        model,
        TrainerConfig(
            lr=0.05,
            num_epochs=1,
            save_path=save_path,
            hidden_states_dtype=torch.bfloat16,
            gradient_accumulation_steps=2,
            gradient_checkpointing=True,
            train_call_kwargs={
                "loss_config": resolve_loss_config(
                    ("kl_div" if fsdp else '{"ce": 0.1, "tv": 0.9}') if fused else "ce",
                    "fused" if fused else "eager",
                ),
                "max_anchors": 64,
            },
            fsdp_shard=fsdp,
            log_freq=1,
            max_steps=1,
        ),
        loader_cls(BatchSource(), batch_size=None),  # type: ignore[arg-type]
    )
    trainer.setup_model()
    trainer.optimizers = [torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)]
    trainer.schedulers = []
    trainer.global_step = 0
    torch.manual_seed(41)
    torch.get_device_module("npu").manual_seed(41)
    with patch("speculators.train.trainer.metric_logger.info") as metrics:
        trainer.train_epoch(0)
    assert trainer.global_step == 1
    (interval,) = metrics.call_args.args
    device = next(model.parameters()).device
    profile = interval["profile"]
    peaks_and_time = torch.tensor(
        [profile["peak_allocated_mb"], profile["step_ms"]], device=device
    )
    dist.all_reduce(peaks_and_time, op=dist.ReduceOp.MAX)
    peak, step_ms = peaks_and_time.tolist()
    parameters = _trainable_parameters(model)
    if fsdp and sp_size > 1:
        assert get_dp_size() > 1
        weight = model.backbone.fc.weight
        assert isinstance(weight, DTensor)
        assert weight.device_mesh.size() == get_dp_size()
        assert weight.to_local().shape[0] < weight.shape[0]
        trainer.checkpointer.save_checkpoint(model, trainer.optimizers, 0)
        checkpointer = DistributedCheckpointer(save_path)
        assert checkpointer.previous_epoch == 0
        with torch.no_grad():
            model.backbone.fc.weight.zero_()
        checkpointer.load_model_state_dict(model, float_dtype=torch.float32)
        checkpointer.load_optimizer_state_dict(
            model, trainer.optimizers, float_dtype=torch.float32
        )
        # The checkpointer stores BF16 weights.
        restored = _trainable_parameters(model)
        for name, before in parameters.items():
            torch.testing.assert_close(restored[name], before.bfloat16().float())
    return interval["train"], parameters, peak, step_ms


def _trainable_parameters(model):
    return {
        name: (parameter.full_tensor() if isinstance(parameter, DTensor) else parameter)
        .detach()
        .cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _worker(seq_len, save_path, *, fsdp, fused, sample_from_anchor):
    maybe_setup_distributed(sp_size=_NPU_COUNT)
    try:
        initial = _build_model(sample_from_anchor)
        ref, ref_params, ref_peak, ref_ms = _train_update(
            initial, seq_len, save_path, 1, fsdp=fsdp, fused=fused
        )
        gc.collect()
        torch.get_device_module("npu").empty_cache()
        actual, params, peak, sp_ms = _train_update(
            initial, seq_len, save_path, _NPU_COUNT, fsdp=fsdp, fused=fused
        )
        for metric in ("loss", "accept_rate", "confidence_abs_error"):
            torch.testing.assert_close(
                actual[metric], ref[metric], atol=1e-2, rtol=3e-3
            )
        for name, value in params.items():
            start = initial.get_parameter(name).detach()
            torch.testing.assert_close(
                value - start,
                ref_params[name] - start,
                atol=4e-4,
                rtol=3e-2,
                msg=f"SP update mismatch for {name}",
            )
        assert any(
            not torch.equal(value, initial.get_parameter(name).detach())
            for name, value in params.items()
        )
        if get_rank() == 0:
            print(  # noqa: T201 - show hardware measurements in the pytest log
                f"seq_len={seq_len}, peak MiB SP=1/2: {ref_peak:.1f}/{peak:.1f}, "
                f"step ms SP=1/2: {ref_ms:.1f}/{sp_ms:.1f}"
            )
        if seq_len == _LONG_CONTEXT:
            assert peak < ref_peak, f"SP=1 peak {ref_peak:.1f}, SP=2 peak {peak:.1f}"
    finally:
        maybe_destroy_distributed()


if __name__ == "__main__":
    # The pytest parent launches the worker via torchrun, which owns the ranks.
    if "LOCAL_RANK" not in os.environ:
        raise RuntimeError("Launch this module through torchrun")
    _worker(
        int(sys.argv[1]),
        sys.argv[2],
        fsdp=bool(int(sys.argv[3])),
        fused=bool(int(sys.argv[4])),
        sample_from_anchor=bool(int(sys.argv[5])),
    )
