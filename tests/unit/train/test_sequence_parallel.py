"""Unit tests for Ulysses sequence parallelism utilities."""

from collections import deque
from typing import Any

import pytest
import torch

from speculators.train.sequence_parallel import (
    maybe_replicate_kv_heads,
    share_online_sp_batch,
    split_batch_for_sp,
)

# ---------------------------------------------------------------------------
# split_batch_for_sp
# ---------------------------------------------------------------------------


class TestSplitBatchForSP:
    def _make_batch(self, seq_len: int = 16):
        return {
            "hidden_states": torch.randn(1, seq_len, 64),
            "verifier_last_hidden_states": torch.randn(1, seq_len, 32),
            "input_ids": torch.arange(seq_len).unsqueeze(0),
            "loss_mask": torch.ones(1, seq_len),
            "position_ids": torch.arange(seq_len).unsqueeze(0),
            "document_ids": torch.zeros(1, seq_len, dtype=torch.long),
        }

    def test_sp_size_1_passthrough(self):
        batch = self._make_batch()
        result = split_batch_for_sp(batch, sp_rank=0, sp_size=1)
        assert result is batch

    def test_split_keys_are_chunked(self):
        batch = self._make_batch(seq_len=16)
        result = split_batch_for_sp(batch, sp_rank=0, sp_size=2)

        for key in (
            "hidden_states",
            "verifier_last_hidden_states",
            "input_ids",
            "loss_mask",
            "position_ids",
        ):
            assert result[key].shape[1] == 8, f"{key} not split"

    def test_document_ids_kept_full(self):
        batch = self._make_batch(seq_len=16)
        result = split_batch_for_sp(batch, sp_rank=0, sp_size=2)
        assert result["document_ids"].shape[1] == 16

    def test_correct_chunk_per_rank(self):
        batch = self._make_batch(seq_len=16)
        r0 = split_batch_for_sp(batch, sp_rank=0, sp_size=2)
        r1 = split_batch_for_sp(batch, sp_rank=1, sp_size=2)

        torch.testing.assert_close(
            torch.cat([r0["input_ids"], r1["input_ids"]], dim=1),
            batch["input_ids"],
        )

    def test_teacher_forcing_lookahead_crosses_the_shard_boundary(self):
        from speculators.models.eagle3.metrics import align_for_step  # noqa: PLC0415

        batch = self._make_batch()
        first = split_batch_for_sp(batch, 0, 2, lookahead=2)
        last = split_batch_for_sp(batch, 1, 2, lookahead=2)
        torch.testing.assert_close(first["input_ids"], batch["input_ids"][:, :10])
        torch.testing.assert_close(last["input_ids"], batch["input_ids"][:, 8:])
        assert first["hidden_states"].shape[1] == 8
        for part, start, end in ((first, 2, 10), (last, 10, 16)):
            logits, targets, _, _ = align_for_step(
                torch.zeros(1, 8, 32),
                part["verifier_last_hidden_states"],
                None,
                None,
                2,
            )
            assert logits.shape[1] == end - start
            torch.testing.assert_close(
                targets, batch["verifier_last_hidden_states"][:, start:end]
            )

    def test_four_way_split(self):
        batch = self._make_batch(seq_len=32)
        chunks = [split_batch_for_sp(batch, sp_rank=r, sp_size=4) for r in range(4)]
        for c in chunks:
            assert c["hidden_states"].shape[1] == 8
        reconstructed = torch.cat([c["input_ids"] for c in chunks], dim=1)
        torch.testing.assert_close(reconstructed, batch["input_ids"])

    def test_scalar_values_passed_through(self):
        batch = self._make_batch(seq_len=8)
        batch["some_scalar"] = 42
        result = split_batch_for_sp(batch, sp_rank=0, sp_size=2)
        assert result["some_scalar"] == 42

    def test_1d_tensor_not_split(self):
        batch = self._make_batch(seq_len=8)
        batch["some_1d"] = torch.tensor([1, 2, 3])
        result = split_batch_for_sp(batch, sp_rank=0, sp_size=2)
        torch.testing.assert_close(result["some_1d"], torch.tensor([1, 2, 3]))


# ---------------------------------------------------------------------------
# maybe_replicate_kv_heads
# ---------------------------------------------------------------------------


class TestMaybeReplicateKVHeads:
    def _make_kv(self, num_kv_heads: int, seq_len: int = 8, head_dim: int = 4):
        key = torch.randn(1, num_kv_heads, seq_len, head_dim)
        value = torch.randn(1, num_kv_heads, seq_len, head_dim)
        return key, value

    def test_no_replication_when_divisible(self):
        key, value = self._make_kv(num_kv_heads=8)
        k_out, v_out = maybe_replicate_kv_heads(key, value, sp_size=4)
        assert k_out.shape[1] == 8
        torch.testing.assert_close(k_out, key)
        torch.testing.assert_close(v_out, value)

    def test_no_replication_sp_size_1(self):
        key, value = self._make_kv(num_kv_heads=4)
        k_out, v_out = maybe_replicate_kv_heads(key, value, sp_size=1)
        assert k_out.shape[1] == 4
        torch.testing.assert_close(k_out, key)

    def test_replication_when_sp_greater_than_kv(self):
        key, value = self._make_kv(num_kv_heads=2)
        k_out, v_out = maybe_replicate_kv_heads(key, value, sp_size=8)
        assert k_out.shape[1] == 8
        # Each original head should be repeated 4 times
        for i in range(4):
            torch.testing.assert_close(k_out[:, i, :, :], key[:, 0, :, :])
        for i in range(4, 8):
            torch.testing.assert_close(k_out[:, i, :, :], key[:, 1, :, :])

    def test_error_kv_not_divisible_by_sp(self):
        key, value = self._make_kv(num_kv_heads=3)
        with pytest.raises(ValueError, match="must be divisible"):
            maybe_replicate_kv_heads(key, value, sp_size=2)

    def test_error_sp_not_divisible_by_kv(self):
        key, value = self._make_kv(num_kv_heads=3)
        with pytest.raises(ValueError, match="must be divisible"):
            maybe_replicate_kv_heads(key, value, sp_size=5)

    def test_sp_equals_kv_heads(self):
        key, value = self._make_kv(num_kv_heads=4)
        k_out, v_out = maybe_replicate_kv_heads(key, value, sp_size=4)
        assert k_out.shape[1] == 4
        torch.testing.assert_close(k_out, key)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_packed_attention_tile_matches_dense_forward_and_backward(groups):
    from speculators.models.attention import _attention_tile  # noqa: PLC0415

    torch.manual_seed(31)
    q = torch.randn(1, 2 * groups, 5, 8, requires_grad=True)
    k = torch.randn(1, 2, 9, 8, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    allowed = torch.arange(5)[:, None] + 3 >= torch.arange(9)[None, :]
    scale = 8**-0.5
    tiled = _attention_tile(q, k, v, allowed, scale)
    reference = torch.nn.functional.scaled_dot_product_attention(
        q,
        k.repeat_interleave(groups, dim=1),
        v.repeat_interleave(groups, dim=1),
        attn_mask=allowed,
        scale=scale,
    )
    torch.testing.assert_close(tiled, reference)
    grad = torch.randn_like(tiled)
    for actual, expected in zip(
        torch.autograd.grad(tiled, (q, k, v), grad),
        torch.autograd.grad(reference, (q, k, v), grad),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("split_batch", [False, True])
def test_share_online_batch_keeps_local_context_and_one_recovery_record(
    monkeypatch, split_batch
):
    from speculators.train import distributed  # noqa: PLC0415
    from speculators.train.recovery import (  # noqa: PLC0415
        RECOVERY_METADATA_KEY,
        RecoveryMetadata,
    )

    rank = 0
    sent: deque[torch.Tensor] = deque()
    broadcasts: deque[torch.Tensor] = deque()
    header = None

    def broadcast_header(payload, **_kwargs):
        nonlocal header
        if rank == 0:
            error, shapes, fields = payload[0]
            header = (error, shapes.copy(), fields.copy())
        else:
            payload[0] = header

    def broadcast_value(value, **_kwargs):
        if rank == 0:
            broadcasts.append(value.clone())
        else:
            value.copy_(broadcasts.popleft())

    monkeypatch.setattr(distributed, "get_sp_group", object)
    monkeypatch.setattr(distributed, "get_sp_size", lambda: 2)
    monkeypatch.setattr(distributed, "get_sp_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda _, local: local)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast_header)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast_value)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    monkeypatch.setattr(
        torch.distributed, "send", lambda value, **kwargs: sent.append(value.clone())
    )
    monkeypatch.setattr(
        torch.distributed, "recv", lambda value, **kwargs: value.copy_(sent.popleft())
    )
    batch: dict[str, Any] = {
        "hidden_states": torch.arange(48).reshape(1, 8, 6),
        "input_ids": torch.arange(8)[None],
        "document_ids": torch.zeros(1, 8, dtype=torch.long),
        "error_records": 1,
        RECOVERY_METADATA_KEY: RecoveryMetadata(failure_count=1),
    }
    device = torch.device("cpu")
    shards = {
        "split_batch": split_batch,
        "shard_context": not split_batch,
        "lookahead": 2,
    }
    leader = share_online_sp_batch(batch, device, **shards)
    rank = 1
    follower = share_online_sp_batch(None, device, **shards)
    torch.testing.assert_close(leader["hidden_states"], batch["hidden_states"][:, :4])
    torch.testing.assert_close(follower["hidden_states"], batch["hidden_states"][:, 4:])
    torch.testing.assert_close(follower["document_ids"], batch["document_ids"])
    assert follower["error_records"] == 1
    assert RECOVERY_METADATA_KEY in leader
    assert RECOVERY_METADATA_KEY not in follower
    if split_batch:
        torch.testing.assert_close(leader["input_ids"], batch["input_ids"][:, :6])
        torch.testing.assert_close(follower["input_ids"], batch["input_ids"][:, 4:])
    else:
        torch.testing.assert_close(follower["input_ids"], batch["input_ids"])
    assert not sent
    assert not broadcasts
