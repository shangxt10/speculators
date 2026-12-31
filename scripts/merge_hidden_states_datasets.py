#!/usr/bin/env python3
"""Merge two preprocessed HF datasets and their offline hidden-state files.

The output preprocessed dataset is ordered as A then B. Hidden states are
renumbered to match the concatenated dataset's storage_index:

    A: hs_0 ... hs_{N_A-1}  ->  output hs_0 ... hs_{N_A-1}
    B: hs_0 ... hs_{N_B-1}  ->  output hs_{N_A} ... hs_{N_A+N_B-1}

Example:
    python scripts/merge_hidden_states_datasets.py \
        --preprocessed-a /hpfs/.../hidden_states/9w_preprocessed \
        --preprocessed-b /hpfs/.../hidden_states/10w_preprocessed \
        --hidden-states-a /hpfs/.../hidden_states/9w_data_hidden_states_1 \
        --hidden-states-b /hpfs/.../hidden_states/10w_data_hidden_states_1 \
        --output-preprocessed /hpfs/.../hidden_states/merged_preprocessed \
        --output-hidden-states /hpfs/.../hidden_states/merged_data_hidden_states \
        --hs-mode hardlink
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

HS_RE = re.compile(r"^hs_(\d+)\.safetensors$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge two preprocessed Arrow datasets and their hidden states."
    )
    parser.add_argument("--preprocessed-a", required=True, type=Path)
    parser.add_argument("--preprocessed-b", required=True, type=Path)
    parser.add_argument("--hidden-states-a", required=True, type=Path)
    parser.add_argument("--hidden-states-b", required=True, type=Path)
    parser.add_argument("--output-preprocessed", required=True, type=Path)
    parser.add_argument("--output-hidden-states", required=True, type=Path)
    parser.add_argument(
        "--hs-mode",
        choices=("symlink", "hardlink", "copy"),
        default="hardlink",
        help="How to place hidden-state files in the output directory (default: hardlink).",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=None,
        help="Optional num_proc passed to datasets.save_to_disk.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow deleting existing output directories.",
    )
    parser.add_argument(
        "--allow-missing-hidden-states",
        action="store_true",
        help="Allow missing hs_*.safetensors files instead of failing.",
    )
    parser.add_argument(
        "--recompute-token-freq",
        action="store_true",
        help="Recount token_freq.pt from the merged dataset instead of summing source token_freq.pt files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate and print what would be done; do not write anything.",
    )
    return parser.parse_args()


def validate_paths(args: argparse.Namespace) -> None:
    for name, path in (
        ("preprocessed-a", args.preprocessed_a),
        ("preprocessed-b", args.preprocessed_b),
        ("hidden-states-a", args.hidden_states_a),
        ("hidden-states-b", args.hidden_states_b),
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"{name} directory does not exist: {path}")

    a_res = args.preprocessed_a.resolve()
    b_res = args.preprocessed_b.resolve()
    if a_res == b_res:
        raise ValueError("preprocessed-a and preprocessed-b must be different directories")

    out_paths = (args.output_preprocessed.resolve(), args.output_hidden_states.resolve())
    if len(set(out_paths)) != 2:
        raise ValueError("output-preprocessed and output-hidden-states must differ")

    for out in out_paths:
        for src in (a_res, b_res, args.hidden_states_a.resolve(), args.hidden_states_b.resolve()):
            if out == src:
                raise ValueError(f"Output path must not equal an input path: {out}")


def check_output_dir(path: Path, *, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. Pass --overwrite to replace it."
        )
    if not path.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {path}")
    shutil.rmtree(path)


def collect_hs_files(
    directory: Path,
    *,
    row_count: int,
    label: str,
    allow_missing: bool,
) -> dict[int, Path]:
    files: dict[int, Path] = {}
    out_of_range: list[int] = []

    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        match = HS_RE.match(entry.name)
        if not match:
            continue
        idx = int(match.group(1))
        if idx >= row_count:
            out_of_range.append(idx)
            continue
        files[idx] = entry

    if out_of_range:
        raise ValueError(
            f"{label}: found hidden-state indices >= row_count ({row_count}): "
            f"{sorted(out_of_range)[:20]}"
        )

    missing = [i for i in range(row_count) if i not in files]
    if missing:
        message = (
            f"{label}: {len(missing)}/{row_count} hidden-state files missing; "
            f"first missing indices: {missing[:20]}"
        )
        if allow_missing:
            print(f"[WARN] {message}", file=sys.stderr)
        else:
            raise ValueError(
                f"{message}. Pass --allow-missing-hidden-states to allow this."
            )
    return files


def merge_preprocessed(
    a: Path,
    b: Path,
    output: Path,
    *,
    num_proc: int | None,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, int, object]:
    from datasets import concatenate_datasets, load_from_disk

    print(f"[INFO] Loading preprocessed A: {a}")
    ds_a = load_from_disk(str(a))
    print(f"[INFO] Loading preprocessed B: {b}")
    ds_b = load_from_disk(str(b))

    if ds_a.features != ds_b.features:
        raise ValueError(
            "Preprocessed datasets have different features:\n"
            f"A: {ds_a.features}\nB: {ds_b.features}"
        )

    n_a, n_b = len(ds_a), len(ds_b)
    print(f"[INFO] Rows: A={n_a}, B={n_b}, merged={n_a + n_b}")
    print(f"[INFO] Features: {ds_a.features}")

    if dry_run:
        return n_a, n_b, ds_a.features

    check_output_dir(output, overwrite=overwrite)
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Concatenating and writing preprocessed dataset to: {output}")
    merged = concatenate_datasets([ds_a, ds_b])
    if num_proc is None:
        merged.save_to_disk(str(output))
    else:
        merged.save_to_disk(str(output), num_proc=num_proc)
    print(f"[INFO] Preprocessed dataset written: {len(merged)} rows")
    return n_a, n_b, ds_a.features


def _compute_token_freq(dataset) -> dict[int, int]:
    import torch

    combined: Counter[int] = Counter()
    for item in dataset:
        input_ids = item["input_ids"]
        loss_mask = item["loss_mask"]
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids)
        if not isinstance(loss_mask, torch.Tensor):
            loss_mask = torch.as_tensor(loss_mask)
        masked_token_ids = input_ids[loss_mask.to(torch.bool)]
        unique_ids, counts = masked_token_ids.unique(return_counts=True)
        combined.update(
            dict(zip(unique_ids.tolist(), counts.tolist(), strict=True))
        )
    return {int(k): int(v) for k, v in combined.items()}


def merge_token_freq(
    a: Path,
    b: Path,
    output: Path,
    *,
    recompute: bool,
) -> None:
    import torch

    out_path = output / "token_freq.pt"
    if recompute:
        from datasets import load_from_disk

        print(f"[INFO] Recomputing token_freq.pt from merged dataset: {output}")
        merged = load_from_disk(str(output))
        freq = _compute_token_freq(merged)
        torch.save(freq, out_path)
        print(f"[INFO] token_freq.pt written: {out_path} ({len(freq)} tokens)")
        return

    paths = [a / "token_freq.pt", b / "token_freq.pt"]
    if not all(p.exists() for p in paths):
        missing = [str(p) for p in paths if not p.exists()]
        print(
            f"[WARN] token_freq.pt not found for: {missing}; "
            "recomputing from merged dataset",
            file=sys.stderr,
        )
        from datasets import load_from_disk

        merged = load_from_disk(str(output))
        freq = _compute_token_freq(merged)
        torch.save(freq, out_path)
        print(f"[INFO] token_freq.pt written: {out_path} ({len(freq)} tokens)")
        return

    combined: Counter[int] = Counter()
    source_total = 0
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError(f"Unexpected token_freq.pt type at {path}: {type(data)}")
        normalized = {int(k): int(v) for k, v in data.items()}
        combined.update(normalized)
        source_total += sum(normalized.values())

    torch.save(dict(combined), out_path)
    output_total = sum(combined.values())
    if output_total != source_total:
        raise RuntimeError(
            f"Combined token frequency total mismatch: {output_total} != {source_total}"
        )
    print(
        f"[INFO] Combined token_freq.pt written: {out_path} "
        f"({len(combined)} tokens, total count={output_total})"
    )


def place_file(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(os.path.abspath(src), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown hidden-state mode: {mode}")


def merge_hidden_states(
    a_dir: Path,
    b_dir: Path,
    output: Path,
    *,
    n_a: int,
    n_b: int,
    mode: str,
    overwrite: bool,
    dry_run: bool,
    allow_missing: bool,
) -> set[int]:
    files_a = collect_hs_files(
        a_dir, row_count=n_a, label="hidden-states-a", allow_missing=allow_missing
    )
    files_b = collect_hs_files(
        b_dir, row_count=n_b, label="hidden-states-b", allow_missing=allow_missing
    )
    print(
        f"[INFO] Hidden-state files: A={len(files_a)}/{n_a}, "
        f"B={len(files_b)}/{n_b}"
    )
    print(
        f"[INFO] Index mapping: A hs_i -> hs_i; "
        f"B hs_i -> hs_{n_a}+i; mode={mode}"
    )

    expected = set(files_a) | {n_a + idx for idx in files_b}
    if dry_run:
        return expected

    check_output_dir(output, overwrite=overwrite)
    output.mkdir(parents=True, exist_ok=True)

    total = 0
    for idx, src in sorted(files_a.items()):
        place_file(src, output / f"hs_{idx}.safetensors", mode)
        total += 1
        if total % 5000 == 0:
            print(f"[INFO] Processed {total} hidden-state files...")

    for idx, src in sorted(files_b.items()):
        place_file(src, output / f"hs_{n_a + idx}.safetensors", mode)
        total += 1
        if total % 5000 == 0:
            print(f"[INFO] Processed {total} hidden-state files...")

    print(f"[INFO] Hidden states merged: {total} files -> {output}")
    return expected


def validate_outputs(
    preprocessed: Path,
    hidden_states: Path,
    *,
    expected_rows: int,
    expected_features: object,
    expected_hs_indices: set[int],
) -> None:
    import torch
    from datasets import load_from_disk

    for filename in ("dataset_info.json", "state.json", "token_freq.pt"):
        path = preprocessed / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing required output artifact: {path}")

    info = json.loads((preprocessed / "dataset_info.json").read_text(encoding="utf-8"))
    state = json.loads((preprocessed / "state.json").read_text(encoding="utf-8"))
    if not isinstance(info, dict) or not isinstance(state, dict):
        raise ValueError("dataset_info.json / state.json must contain JSON objects")

    data_files = state.get("_data_files", state.get("data_files"))
    if isinstance(data_files, list):
        for entry in data_files:
            filename = entry.get("filename") if isinstance(entry, dict) else entry
            if filename and not (preprocessed / filename).is_file():
                raise FileNotFoundError(
                    f"state.json references missing Arrow file: {preprocessed / filename}"
                )

    merged = load_from_disk(str(preprocessed))
    if len(merged) != expected_rows:
        raise RuntimeError(
            f"Merged dataset row count mismatch: {len(merged)} != {expected_rows}"
        )
    if merged.features != expected_features:
        raise RuntimeError("Merged dataset features do not match source features")

    token_freq = torch.load(
        preprocessed / "token_freq.pt", map_location="cpu", weights_only=True
    )
    if not isinstance(token_freq, dict):
        raise ValueError(
            f"token_freq.pt must contain a dict, got {type(token_freq)}"
        )

    actual_hs: set[int] = set()
    for entry in hidden_states.iterdir():
        match = HS_RE.match(entry.name)
        if match and entry.is_file():
            actual_hs.add(int(match.group(1)))
    if actual_hs != expected_hs_indices:
        missing = sorted(expected_hs_indices - actual_hs)
        extra = sorted(actual_hs - expected_hs_indices)
        raise RuntimeError(
            "Merged hidden-state files do not match expected indices: "
            f"missing={missing[:20]}, extra={extra[:20]}"
        )

    print(
        f"[INFO] Verified output artifacts: rows={len(merged)}, "
        f"hidden_states={len(actual_hs)}, token_freq_tokens={len(token_freq)}"
    )


def main() -> None:
    args = parse_args()
    validate_paths(args)

    n_a, n_b, features = merge_preprocessed(
        args.preprocessed_a,
        args.preprocessed_b,
        args.output_preprocessed,
        num_proc=args.num_proc,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        merge_token_freq(
            args.preprocessed_a,
            args.preprocessed_b,
            args.output_preprocessed,
            recompute=args.recompute_token_freq,
        )

    expected_hs = merge_hidden_states(
        args.hidden_states_a,
        args.hidden_states_b,
        args.output_hidden_states,
        n_a=n_a,
        n_b=n_b,
        mode=args.hs_mode,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        allow_missing=args.allow_missing_hidden_states,
    )

    if args.dry_run:
        print("[INFO] Dry run complete; no files written.")
        return

    validate_outputs(
        args.output_preprocessed,
        args.output_hidden_states,
        expected_rows=n_a + n_b,
        expected_features=features,
        expected_hs_indices=expected_hs,
    )

    print("[INFO] Merge complete.")
    print(f"  preprocessed: {args.output_preprocessed}")
    print(f"  hidden states: {args.output_hidden_states}")


if __name__ == "__main__":
    main()
