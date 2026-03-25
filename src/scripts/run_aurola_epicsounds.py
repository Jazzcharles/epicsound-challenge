#!/usr/bin/env python3
"""Run AuroLA retrieval-style inference on EPIC-Sounds val/test splits.

Single-process and DDP-style distributed inference are both supported.
Pipeline:
1) Build class text embeddings from EPIC-Sounds class labels.
2) Build audio embeddings for each segment in split annotations.
3) Compute similarity scores: audio_feat @ class_text_feat.T
4) Save EPIC-compatible score pkl: {'annotation_id', 'interaction_output'}.
"""

from __future__ import annotations

import argparse
import os
import pickle
import tempfile
import wave
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from qwen_omni_utils import process_mm_info
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration


def add_embed_token(tokenizer, model, emb_token: str = "<emb>") -> int:
    emb_tokens = [emb_token]
    num_new_tokens = tokenizer.add_tokens(emb_tokens)
    if num_new_tokens > 0:
        model.resize_token_embeddings(len(tokenizer))
    emb_token_ids = tokenizer.convert_tokens_to_ids(emb_tokens)
    model.config.emb_token_ids = emb_token_ids
    return emb_token_ids[0]


def process_input(processor, messages, device: str):
    texts = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(
        text=texts,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    return inputs.to(device)


def get_embed_feature(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    embed_index: int,
) -> torch.Tensor:
    embed_indices = torch.argmax((input_ids == embed_index).int(), dim=1)
    return hidden_states[torch.arange(len(embed_indices)), embed_indices - 1]


def write_wav_float32(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.squeeze()
    if audio.size == 0:
        audio = np.zeros((1,), dtype=np.float32)
    audio = np.clip(audio, -1.0, 1.0)
    pcm16 = (audio * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def batch_iter(n: int, batch_size: int) -> Iterable[Tuple[int, int]]:
    for s in range(0, n, batch_size):
        yield s, min(s + batch_size, n)


def build_class_texts(
    annotations_dir: Path,
    train_list: str,
    val_list: str,
) -> Tuple[List[str], np.ndarray]:
    train_df = pd.read_pickle(annotations_dir / train_list)
    val_df = pd.read_pickle(annotations_dir / val_list)
    all_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)

    if "class_id" not in all_df.columns or "class" not in all_df.columns:
        raise ValueError("Train/val annotations must contain 'class_id' and 'class'.")

    class_df = (
        all_df[["class_id", "class"]]
        .drop_duplicates("class_id")
        .sort_values("class_id")
    )
    class_ids = class_df["class_id"].to_numpy(dtype=np.int64)
    expected = np.arange(class_ids.min(), class_ids.max() + 1)
    if not np.array_equal(class_ids, expected):
        raise ValueError(
            "Class IDs are not contiguous. Please provide explicit class mapping logic."
        )

    class_texts = class_df["class"].astype(str).tolist()
    return class_texts, class_ids


def make_audio_messages(audio_paths: Sequence[Path], prompt: str):
    return [
        [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": str(p)},
                    {"type": "text", "text": prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "<emb>."}],
            },
        ]
        for p in audio_paths
    ]


def make_text_messages(texts: Sequence[str], prompt_suffix: str):
    return [
        [
            {
                "role": "user",
                "content": [{"type": "text", "text": f"{t}\n{prompt_suffix}"}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "<emb>."}],
            },
        ]
        for t in texts
    ]


def encode_text_embeddings(
    model,
    processor,
    device: str,
    emb_token_id: int,
    class_texts: Sequence[str],
    text_batch_size: int,
    prompt_suffix: str,
) -> torch.Tensor:
    all_feats = []
    messages = make_text_messages(class_texts, prompt_suffix=prompt_suffix)

    for s, e in batch_iter(len(messages), text_batch_size):
        batch_messages = messages[s:e]
        inputs = process_input(processor, batch_messages, device)
        with torch.inference_mode():
            out = model(
                **inputs,
                output_hidden_states=True,
                return_dict=True,
                use_audio_in_video=False,
            )
            feat = get_embed_feature(out.hidden_states[-1], inputs["input_ids"], emb_token_id)
            feat = F.normalize(feat, dim=-1)
            all_feats.append(feat)

    return torch.cat(all_feats, dim=0)


def init_distributed(args):
    if not args.ddp:
        return 0, 1, 0

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(args.local_rank)))

    if world_size <= 1:
        return rank, world_size, local_rank

    if not torch.cuda.is_available() and not args.force_cpu:
        raise RuntimeError("DDP mode requires CUDA. Use single process for CPU inference.")

    backend = "nccl" if torch.cuda.is_available() and not args.force_cpu else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return rank, world_size, local_rank


def cleanup_distributed(world_size: int):
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def distributed_gather_records(local_records, world_size: int, rank: int):
    if world_size == 1:
        return local_records

    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_records)
    if rank != 0:
        return None

    merged = []
    for rec in gathered:
        merged.extend(rec)
    return merged


def run_inference(args):
    rank, world_size, local_rank = init_distributed(args)

    annotations_dir = Path(args.annotations_dir)
    output_pkl = Path(args.output_pkl)

    ann_name = args.test_list if args.split == "test" else args.val_list
    ann_df = pd.read_pickle(annotations_dir / ann_name)
    if args.max_items > 0:
        ann_df = ann_df.iloc[: args.max_items].copy()

    class_texts, class_ids = build_class_texts(
        annotations_dir=annotations_dir,
        train_list=args.train_list,
        val_list=args.val_list,
    )

    if torch.cuda.is_available() and not args.force_cpu:
        if args.ddp:
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cuda"
        dtype = torch.bfloat16
    else:
        device = "cpu"
        dtype = torch.float32

    if rank == 0:
        print(f"World size: {world_size}")
        print(f"Device: {device}")
        print(f"Loading model from: {args.model_path}")

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=None,
    )
    model.to(device)
    model.eval()

    processor = AutoProcessor.from_pretrained(args.model_path, use_fast=False)
    tokenizer = processor.tokenizer
    emb_token_id = add_embed_token(tokenizer, model)

    if rank == 0:
        print(f"Encoding {len(class_texts)} class text embeddings...")
    class_feat = encode_text_embeddings(
        model=model,
        processor=processor,
        device=device,
        emb_token_id=emb_token_id,
        class_texts=class_texts,
        text_batch_size=args.text_batch_size,
        prompt_suffix=args.text_prompt,
    )

    ann_ids = ann_df["annotation_id"].astype(str).tolist()
    video_ids = ann_df["video_id"].astype(str).tolist()
    starts = ann_df["start_sample"].astype(int).tolist()
    stops = ann_df["stop_sample"].astype(int).tolist()
    labels = ann_df["class_id"].to_numpy(dtype=np.int64) if "class_id" in ann_df.columns else None

    # Shard by global index for DDP inference.
    shard_indices = list(range(rank, len(ann_ids), world_size))

    local_records = []
    with h5py.File(args.audio_data_file, "r") as h5f, tempfile.TemporaryDirectory(
        prefix=f"aurola_epicsounds_r{rank}_"
    ) as tmpdir:
        tmpdir_path = Path(tmpdir)

        for bi, (s, e) in enumerate(batch_iter(len(shard_indices), args.batch_size), start=1):
            batch_global_idxs = shard_indices[s:e]
            wav_paths = []
            for gi in batch_global_idxs:
                clip = np.asarray(h5f[video_ids[gi]][starts[gi] : stops[gi]], dtype=np.float32)
                wav_path = tmpdir_path / f"{ann_ids[gi]}.wav"
                write_wav_float32(wav_path, clip, sample_rate=args.sample_rate)
                wav_paths.append(wav_path)

            audio_messages = make_audio_messages(wav_paths, prompt=args.audio_prompt)
            audio_inputs = process_input(processor, audio_messages, device)

            with torch.inference_mode():
                audio_out = model(
                    **audio_inputs,
                    output_hidden_states=True,
                    return_dict=True,
                    use_audio_in_video=False,
                )
                audio_feat = get_embed_feature(
                    audio_out.hidden_states[-1], audio_inputs["input_ids"], emb_token_id
                )
                audio_feat = F.normalize(audio_feat, dim=-1)
                score = (audio_feat @ class_feat.T).float().cpu().numpy()  # [B, num_classes]

            for row_idx, gi in enumerate(batch_global_idxs):
                label_val = int(labels[gi]) if labels is not None else None
                local_records.append((gi, ann_ids[gi], score[row_idx], label_val))

            if args.log_every > 0 and bi % args.log_every == 0:
                print(f"[Rank {rank}] Processed {e}/{len(shard_indices)} local clips")

    merged_records = distributed_gather_records(local_records, world_size, rank)

    if rank == 0:
        merged_records.sort(key=lambda x: x[0])
        merged_ann_ids = [r[1] for r in merged_records]
        scores = np.stack([r[2] for r in merged_records], axis=0).astype(np.float32)

        if scores.shape[1] != len(class_ids):
            raise RuntimeError(
                f"Score dim mismatch: got {scores.shape[1]} classes, expected {len(class_ids)}"
            )

        result = {
            "annotation_id": np.array(merged_ann_ids, dtype=object),
            "interaction_output": scores,
        }

        if labels is not None:
            merged_labels = np.array([r[3] for r in merged_records], dtype=np.int64)
            result["label"] = merged_labels

        output_pkl.parent.mkdir(parents=True, exist_ok=True)
        with output_pkl.open("wb") as f:
            pickle.dump(result, f)

        print(f"Saved scores to: {output_pkl}")

        if labels is not None:
            preds = np.argmax(scores, axis=1)
            top1 = float((preds == merged_labels).mean() * 100.0)
            top5 = float(
                np.mean(
                    [merged_labels[i] in np.argsort(scores[i])[-5:] for i in range(len(merged_labels))]
                )
                * 100.0
            )
            print(f"Validation top1: {top1:.2f}%")
            print(f"Validation top5: {top5:.2f}%")

    cleanup_distributed(world_size)


def parse_args():
    p = argparse.ArgumentParser("AuroLA EPIC-Sounds inference")
    p.add_argument("--model-path", default="Jazzcharles/AuroLA-7B")
    p.add_argument("--audio-data-file", required=True)
    p.add_argument("--annotations-dir", required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)

    p.add_argument("--train-list", default="EPIC_Sounds_train.pkl")
    p.add_argument("--val-list", default="EPIC_Sounds_validation.pkl")
    p.add_argument("--test-list", default="EPIC_Sounds_recognition_test_timestamps.pkl")

    p.add_argument("--output-pkl", required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--text-batch-size", type=int, default=32)
    p.add_argument("--sample-rate", type=int, default=24000)

    p.add_argument("--audio-prompt", default="Summarize above audio in one word:")
    p.add_argument("--text-prompt", default="Summarize above sentence in one word:")

    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--force-cpu", action="store_true")

    p.add_argument("--ddp", action="store_true", help="Enable DDP-style multi-process inference")
    p.add_argument("--local-rank", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    run_inference(args)


if __name__ == "__main__":
    main()
