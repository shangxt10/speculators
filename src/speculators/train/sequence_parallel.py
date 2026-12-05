"""Ulysses sequence parallelism utilities.

Provides batch splitting and all-to-all communication primitives
for distributing packed sequences across SP ranks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

_SPLIT_KEYS = frozenset(
    {
        "hidden_states",
        "verifier_last_hidden_states",
        "input_ids",
        "loss_mask",
        "position_ids",
    }
)

_MIN_SPLIT_NDIM = 2


# ---------------------------------------------------------------------------
# Differentiable all-to-all primitive (torch.compile-friendly custom op)
# ---------------------------------------------------------------------------


@torch.library.custom_op("speculators::all_to_all_sp", mutates_args=())
def all_to_all_sp(
    input_tensor: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
) -> torch.Tensor:
    from speculators.train.distributed import get_sp_group, get_sp_size  # noqa: PLC0415

    sp_size = get_sp_size()
    if sp_size == 1:
        # torch.library custom ops must not alias their input.
        return input_tensor.clone()

    if input_tensor.shape[scatter_dim] % sp_size:
        raise ValueError("All-to-all scatter dimension must be divisible by sp_size")

    # The equal-split tensor collective works with NCCL, HCCL, and Gloo.
    # Its leading dimension holds one contiguous message per destination.
    send = input_tensor.movedim(scatter_dim, 0).contiguous()
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=get_sp_group())
    parts = receive.movedim(0, scatter_dim).chunk(sp_size, dim=scatter_dim)
    return torch.cat(parts, dim=gather_dim).contiguous()


@all_to_all_sp.register_fake
def _all_to_all_sp_fake(
    input_tensor: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
) -> torch.Tensor:
    from speculators.train.distributed import get_sp_size  # noqa: PLC0415

    sp_size = get_sp_size()
    if sp_size == 1:
        return input_tensor.new_empty(input_tensor.shape)

    shape = list(input_tensor.shape)
    shape[scatter_dim] //= sp_size
    shape[gather_dim] *= sp_size
    return input_tensor.new_empty(shape)


def _all_to_all_sp_setup(ctx, inputs, output):  # noqa: ARG001
    _, scatter_dim, gather_dim = inputs
    ctx.scatter_dim = scatter_dim
    ctx.gather_dim = gather_dim


def _all_to_all_sp_backward(ctx, grad_output):
    return (
        torch.ops.speculators.all_to_all_sp(
            grad_output, ctx.gather_dim, ctx.scatter_dim
        ),
        None,
        None,
    )


torch.library.register_autograd(
    "speculators::all_to_all_sp",
    _all_to_all_sp_backward,
    setup_context=_all_to_all_sp_setup,
)


# ---------------------------------------------------------------------------
# Batch splitting
# ---------------------------------------------------------------------------


def split_batch_for_sp(
    batch: dict[str, torch.Tensor],
    sp_rank: int,
    sp_size: int,
    *,
    lookahead: int = 0,
) -> dict[str, torch.Tensor]:
    """Split batch tensors along the sequence dimension for SP.

    Optional lookahead retains teacher-forcing targets across shard boundaries.
    Tensors in ``_SPLIT_KEYS`` are chunked along dim 1 and the chunk
    for *sp_rank* is kept.  ``document_ids`` is kept full (needed for
    attention mask construction over the global sequence).

    """
    if sp_size <= 1:
        return batch

    out: dict[str, torch.Tensor] = {}

    for key, tensor in batch.items():
        if (
            key in _SPLIT_KEYS
            and isinstance(tensor, torch.Tensor)
            and tensor.dim() >= _MIN_SPLIT_NDIM
        ):
            start, end = _sp_slice(key, tensor.shape[1], sp_rank, sp_size, lookahead)
            out[key] = tensor[:, start:end].contiguous()
        else:
            out[key] = tensor

    return out


def _sp_slice(
    key: str, seq_len: int, sp_rank: int, sp_size: int, lookahead: int
) -> tuple[int, int]:
    if seq_len % sp_size:
        raise ValueError(
            f"Sequence length ({seq_len}) of '{key}' must be divisible "
            f"by sp_size ({sp_size})"
        )
    chunk_size = seq_len // sp_size
    start = sp_rank * chunk_size
    end = start + chunk_size
    if key in {"input_ids", "loss_mask", "verifier_last_hidden_states"}:
        end = min(end + lookahead, seq_len)
    return start, end


def share_online_sp_batch(
    batch: dict[str, Any] | str | None,
    device: torch.device,
    *,
    split_batch: bool,
    shard_context: bool,
    lookahead: int,
) -> dict[str, Any]:
    """Distribute one leader's batch while transferring only local input shards."""
    from speculators.train.distributed import (  # noqa: PLC0415
        get_sp_group,
        get_sp_rank,
        get_sp_size,
    )
    from speculators.train.recovery import RECOVERY_METADATA_KEY  # noqa: PLC0415

    group = get_sp_group()
    if group is None:
        raise RuntimeError("Sequence parallel process group was not initialized")
    sp_rank, sp_size = get_sp_rank(), get_sp_size()
    src = dist.get_global_rank(group, 0)
    tensors = {}
    fields = {}
    error = batch if isinstance(batch, str) else None
    if isinstance(batch, dict):
        tensors = {
            key: val for key, val in batch.items() if isinstance(val, torch.Tensor)
        }
        fields = {key: val for key, val in batch.items() if key not in tensors}
    elif sp_rank == 0 and error is None:
        error = "SP leader did not produce an online batch"

    headers = {key: (value.shape, value.dtype) for key, value in tensors.items()}
    payload: list[Any] = [(error, headers, fields) if sp_rank == 0 else None]
    dist.broadcast_object_list(payload, src=src, group=group, device=device)
    error, headers, fields = payload[0]
    failed = torch.tensor(int(error is not None), dtype=torch.int32, device=device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        raise RuntimeError(error or "An SP leader failed while reading an online batch")

    if sp_rank != 0:
        fields.pop(RECOVERY_METADATA_KEY, None)  # count one failure per logical batch
    for key, (shape, dtype) in headers.items():
        sharded = len(shape) >= _MIN_SPLIT_NDIM and (
            (split_batch and key in _SPLIT_KEYS)
            or (shard_context and key == "hidden_states")
        )
        if not sharded:
            value = (
                tensors[key].to(device, non_blocking=True).contiguous()
                if sp_rank == 0
                else torch.empty(shape, dtype=dtype, device=device)
            )
            dist.broadcast(value, src=src, group=group)
            fields[key] = value
            continue

        if sp_rank == 0:
            # Send peer shards first so the leader only stages one slice at a time.
            for owner in range(1, sp_size):
                start, end = _sp_slice(key, shape[1], owner, sp_size, lookahead)
                value = tensors[key][:, start:end].to(device).contiguous()
                dist.send(value, dst=dist.get_global_rank(group, owner), group=group)
                del value
            start, end = _sp_slice(key, shape[1], 0, sp_size, lookahead)
            fields[key] = (
                tensors[key][:, start:end].to(device, non_blocking=True).contiguous()
            )
        else:
            start, end = _sp_slice(key, shape[1], sp_rank, sp_size, lookahead)
            fields[key] = torch.empty(
                (shape[0], end - start, *shape[2:]), dtype=dtype, device=device
            )
            dist.recv(fields[key], src=src, group=group)
    return fields


# ---------------------------------------------------------------------------
# GQA head replication
# ---------------------------------------------------------------------------


def maybe_replicate_kv_heads(
    key: torch.Tensor,
    value: torch.Tensor,
    sp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replicate KV heads when ``sp_size > num_kv_heads`` for GQA models.

    When ``sp_size <= num_kv_heads``, validates divisibility and returns
    K/V unchanged.  When ``sp_size > num_kv_heads``, replicates each KV
    head so the total becomes divisible by ``sp_size``, allowing the
    all-to-all scatter to split heads evenly across SP ranks.

    Args:
        key: ``(B, num_kv_heads, S, D)``
        value: ``(B, num_kv_heads, S, D)``
        sp_size: Sequence-parallel world size.
    """
    num_kv_heads = key.shape[1]

    if sp_size <= num_kv_heads:
        if num_kv_heads % sp_size != 0:
            raise ValueError(
                f"num_kv_heads ({num_kv_heads}) must be divisible by "
                f"sp_size ({sp_size})"
            )
        return key, value

    if sp_size % num_kv_heads != 0:
        raise ValueError(
            f"sp_size ({sp_size}) must be divisible by "
            f"num_kv_heads ({num_kv_heads}) when sp_size > num_kv_heads"
        )

    replication_factor = sp_size // num_kv_heads
    key = key.repeat_interleave(replication_factor, dim=1)
    value = value.repeat_interleave(replication_factor, dim=1)
    return key, value


# ---------------------------------------------------------------------------
# Ulysses scatter / gather for attention
# ---------------------------------------------------------------------------


def ulysses_scatter(
    x: torch.Tensor,
    sp_group: ProcessGroup,  # noqa: ARG001
    sp_size: int,  # noqa: ARG001
) -> torch.Tensor:
    """All-to-all: sequence-parallel to head-parallel layout.

    Input:  ``(B, H, S_local, D)``
    Output: ``(B, H // sp_size, S_full, D)``

    Scatters heads (dim 1) and gathers sequence chunks (dim 2).
    Gradients flow back through the reverse all-to-all automatically.
    """
    return torch.ops.speculators.all_to_all_sp(x, 1, 2)


def ulysses_gather(
    x: torch.Tensor,
    sp_group: ProcessGroup,  # noqa: ARG001
    sp_size: int,  # noqa: ARG001
) -> torch.Tensor:
    """All-to-all: head-parallel to sequence-parallel layout.

    Input:  ``(B, H_local, S_full, D)``
    Output: ``(B, H_local * sp_size, S_full // sp_size, D)``

    Inverse of :func:`ulysses_scatter`.
    """
    return torch.ops.speculators.all_to_all_sp(x, 2, 1)


# ---------------------------------------------------------------------------
# DFlash-specific Ulysses attention
# ---------------------------------------------------------------------------


def dflash_flex_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    scaling: float | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Ulysses SP attention for DFlash with asymmetric Q/KV.

    DFlash K/V are ``[context | noise]`` concatenated along the sequence
    dim.  A naive all-to-all would interleave context and noise from
    different ranks, breaking the mask.  This function splits K/V at
    ``ctx_len``, does separate all-to-alls, and concatenates
    ``[global_ctx | global_noise]`` to preserve the layout that
    ``create_anchor_block_mask_mod`` expects.

    Falls back to the base ``flex_attention_forward`` when SP is
    inactive (``sp_size <= 1``).
    """
    from speculators.train.distributed import get_sp_size  # noqa: PLC0415

    sp_size = get_sp_size()

    if sp_size <= 1:
        from speculators.models.attention import (  # noqa: PLC0415
            flex_attention_forward,
        )

        return flex_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )

    from speculators.models.attention import run_flex_attention  # noqa: PLC0415

    key, value = maybe_replicate_kv_heads(key, value, sp_size)

    # DFlash K/V = [context | noise]. Q is noise-only,
    # so ctx_len = kv_seq_len - q_seq_len.
    ctx_len = key.shape[2] - query.shape[2]

    k_ctx, k_noise = key.split([ctx_len, key.shape[2] - ctx_len], dim=2)
    v_ctx, v_noise = value.split([ctx_len, value.shape[2] - ctx_len], dim=2)

    query = torch.ops.speculators.all_to_all_sp(query, 1, 2)
    k_ctx = torch.ops.speculators.all_to_all_sp(k_ctx, 1, 2)
    k_noise = torch.ops.speculators.all_to_all_sp(k_noise, 1, 2)
    v_ctx = torch.ops.speculators.all_to_all_sp(v_ctx, 1, 2)
    v_noise = torch.ops.speculators.all_to_all_sp(v_noise, 1, 2)

    key = torch.cat([k_ctx, k_noise], dim=2)
    value = torch.cat([v_ctx, v_noise], dim=2)

    attn_output = run_flex_attention(query, key, value, attention_mask, scaling)

    attn_output = torch.ops.speculators.all_to_all_sp(attn_output, 2, 1)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None
