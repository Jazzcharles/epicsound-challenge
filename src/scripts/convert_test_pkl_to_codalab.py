#!/usr/bin/env python3
"""Convert EPIC-Sounds test scores pkl to Codabench submission JSON and ZIP."""

import argparse
import json
import pickle
import zipfile
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert EPIC-Sounds test pkl to Codabench submission format.")
    parser.add_argument(
        "--input-pkl",
        required=True,
        type=Path,
        help="Path to scores pkl (e.g., EPIC_Sounds_recognition_test_timestamps.pkl)",
    )
    parser.add_argument(
        "--output-json",
        default=Path("test.json"),
        type=Path,
        help="Output JSON path (default: ./test.json)",
    )
    parser.add_argument(
        "--output-zip",
        default=Path("my-submission.zip"),
        type=Path,
        help="Output ZIP path (default: ./my-submission.zip)",
    )
    parser.add_argument("--version", default="0.1", help="Challenge version")
    parser.add_argument(
        "--challenge",
        default="audio_based_interaction_recognition",
        help="Challenge name",
    )
    parser.add_argument("--sls-pt", type=int, default=2, help="SLS pretraining level")
    parser.add_argument("--sls-tl", type=int, default=1, help="SLS training labels level")
    parser.add_argument("--sls-td", type=int, default=3, help="SLS training data level")
    parser.add_argument(
        "--t-mod",
        type=int,
        default=0,
        help="Training modality: 0=Audio, 1=Visual, 2=Audio-Visual",
    )
    return parser.parse_args()


def load_pkl(path: Path):
    with path.open("rb") as f:
        obj = pickle.load(f)

    if not isinstance(obj, dict):
        raise ValueError(
            "Unsupported pkl format: expected dict with keys 'annotation_id' and 'interaction_output'."
        )

    if "annotation_id" not in obj or "interaction_output" not in obj:
        raise ValueError(
            "Missing required keys in pkl. Expected keys: 'annotation_id', 'interaction_output'."
        )

    annotation_ids = obj["annotation_id"]
    interaction_output = obj["interaction_output"]

    if len(annotation_ids) != len(interaction_output):
        raise ValueError(
            f"Length mismatch: annotation_id={len(annotation_ids)} vs interaction_output={len(interaction_output)}"
        )

    return annotation_ids, interaction_output


def build_submission(args, annotation_ids, interaction_output):
    results = {}
    for ann_id, scores in zip(annotation_ids, interaction_output):
        class_scores = {str(i): float(score) for i, score in enumerate(scores)}
        results[str(ann_id)] = {"interaction": class_scores}

    return {
        "version": args.version,
        "challenge": args.challenge,
        "sls_pt": args.sls_pt,
        "sls_tl": args.sls_tl,
        "sls_td": args.sls_td,
        "t_mod": args.t_mod,
        "results": results,
    }


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def write_flat_zip(zip_path: Path, json_path: Path):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Flat archive: only store test.json filename, no directory path.
        zf.write(json_path, arcname="test.json")


def main():
    args = parse_args()
    annotation_ids, interaction_output = load_pkl(args.input_pkl)
    submission = build_submission(args, annotation_ids, interaction_output)
    write_json(args.output_json, submission)
    write_flat_zip(args.output_zip, args.output_json)

    print(f"Wrote JSON: {args.output_json}")
    print(f"Wrote ZIP:  {args.output_zip}")
    print(f"Entries:    {len(annotation_ids)}")


if __name__ == "__main__":
    main()
