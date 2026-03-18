from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vg_pipeline.dataset_io import jsonl_output_path_from_json, split_jsonl_output_paths_from_combined, split_output_paths_from_combined
from vg_pipeline.pipeline import PipelineConfig, run_pipeline


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Augment a visual grounding dataset with new prompts.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/home/shm/document/exp/DCAI_2/dataset"))
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--commands-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--cache-jsonl", type=Path, default=None)
    parser.add_argument("--progress-jsonl", type=Path, default=None)
    parser.add_argument("--pause-state-json", type=Path, default=None)
    parser.add_argument("--viz-dir", type=Path, default=None)
    parser.add_argument(
        "--detector-backend",
        choices=["heuristic", "grounding_dino", "mmdet_nuimages"],
        default="mmdet_nuimages",
    )
    parser.add_argument("--detector-model", type=str, default=None)
    parser.add_argument("--detector-checkpoint", type=str, default=None)
    parser.add_argument(
        "--max-objects-per-image",
        type=int,
        default=3,
        help="after score filtering, deterministically sample k from 1..n for each image, then take the top-k detections by confidence",
    )
    parser.add_argument("--image-order", choices=["split_ratio", "sorted"], default="split_ratio")
    parser.add_argument("--train-per-cycle", type=int, default=8)
    parser.add_argument("--test-per-cycle", type=int, default=1)
    parser.add_argument("--val-per-cycle", type=int, default=1)
    parser.add_argument("--min-box-area-ratio", type=float, default=0.002)
    parser.add_argument("--max-box-area-ratio", type=float, default=0.6)
    parser.add_argument(
        "--min-detection-score",
        type=float,
        default=0.5,
        help="only detections with score >= this value will be used for annotation",
    )
    parser.add_argument(
        "--qwen-box-prompt-format",
        choices=["pixel_xyxy", "normalized_xyxy_1000", "normalized_yxxy_1000"],
        default="normalized_yxxy_1000",
    )
    parser.add_argument("--vlm-base-url", type=str, default="http://127.0.0.1:3003/v1")
    parser.add_argument("--vlm-model", type=str, default="Qwen2.5-VL-32B-Instruct")
    parser.add_argument("--vlm-api-key", type=str, default=None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-images", type=int, default=None, help="process at most this many images")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument(
        "--viz-every-n-images",
        type=int,
        default=1,
        help="save one aggregated visualization for every N images in the ordered traversal; default 1 saves each successful image immediately",
    )
    parser.add_argument("--no-box-overlay", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = PipelineConfig(
        dataset_root=args.dataset_root,
        images_dir=args.images_dir,
        commands_dir=args.commands_dir,
        output_json=args.output_json,
        cache_jsonl=args.cache_jsonl,
        progress_jsonl=args.progress_jsonl,
        pause_state_json=args.pause_state_json,
        viz_dir=args.viz_dir,
        detector_backend=args.detector_backend,
        detector_model=args.detector_model,
        detector_checkpoint=args.detector_checkpoint,
        max_objects_per_image=args.max_objects_per_image,
        image_order=args.image_order,
        train_per_cycle=args.train_per_cycle,
        test_per_cycle=args.test_per_cycle,
        val_per_cycle=args.val_per_cycle,
        min_box_area_ratio=args.min_box_area_ratio,
        max_box_area_ratio=args.max_box_area_ratio,
        min_detection_score=args.min_detection_score,
        qwen_box_prompt_format=args.qwen_box_prompt_format,
        vlm_base_url=args.vlm_base_url,
        vlm_model=args.vlm_model,
        vlm_api_key=args.vlm_api_key,
        timeout=args.timeout,
        max_retries=args.max_retries,
        seed=args.seed,
        max_images=args.max_images,
        resume=not args.no_resume,
        save_viz=not args.no_viz,
        viz_every_n_images=args.viz_every_n_images,
        use_box_overlay=not args.no_box_overlay,
    )
    stats = run_pipeline(config)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"output_json: {config.output_json}")
    print(f"output_jsonl: {jsonl_output_path_from_json(config.output_json)}")
    for split, path in split_output_paths_from_combined(config.output_json).items():
        print(f"{split}_output_json: {path}")
    for split, path in split_jsonl_output_paths_from_combined(config.output_json).items():
        print(f"{split}_output_jsonl: {path}")
    print(f"cache_jsonl: {config.cache_jsonl}")
    print(f"progress_jsonl: {config.progress_jsonl}")
    print(f"pause_state_json: {config.pause_state_json}")
    print(f"viz_dir: {config.viz_dir}")
    if stats.get("paused_due_to_api_error"):
        print("pipeline paused because the VLM API returned an error; inspect pause_state_json and rerun later")
        raise SystemExit(75)


if __name__ == "__main__":
    main()
