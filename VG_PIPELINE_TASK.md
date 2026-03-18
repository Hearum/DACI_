# Visual Grounding Augmentation Pipeline

Last updated: 2026-03-18

## Goal

Build a modular Python pipeline to expand the visual grounding dataset under `/home/shm/document/exp/DCAI_2/dataset` by:

- traversing images
- detecting candidate objects
- converting boxes into Qwen-compatible coordinate formats
- asking Qwen2.5-VL-32B-Instruct to generate hard, unique referring expressions
- saving augmented annotations in a format compatible with the existing dataset
- generating visualization outputs for manual review

## Current Local Findings

- The dataset image directory in the current workspace is `dataset/image`, not `dataset/images`.
- Existing annotation files are:
  - `dataset/commands/train_commands.json`
  - `dataset/commands/val_commands.json`
  - `dataset/commands/test_commands.json`
- Existing annotation JSON schema is an object with top-level keys:
  - `commands`
  - `scene_tokens`
- Existing annotation records use:
  - `t2c_img` for image filename
  - `command` for text prompt
  - `2d_box` in `[x, y, w, h]` format
- The requested pipeline output still needs `[xmin, ymin, xmax, ymax]`, so the new writer should preserve both:
  - `bbox` as `xyxy`
  - `2d_box` as `xywh`

## Coordinate Notes

- The local notebook `spatial_understanding.ipynb` explicitly shows point coordinates normalized to `0-1000`.
- The notebook's point visualization converts:
  - `abs_x = x_1000 / 1000 * width`
  - `abs_y = y_1000 / 1000 * height`
- The notebook only proves the normalization scale and point convention; it does not fully specify the box format for the requested Qwen2.5-VL pipeline.
- Therefore the implementation should support configurable Qwen box serialization, instead of hard-coding one irreversible assumption.

## Detector Strategy

- Primary path: support a real detector backend, with Grounding DINO as the first-class option.
- Practical fallback: if no detector model path/weights are available locally, fall back to a no-weight proposal generator based on classical CV heuristics so the pipeline remains runnable.
- Existing annotations show a road-scene domain. The pipeline should auto-derive a default object vocabulary from existing `obj_name` values to help open-vocabulary detection.

## VLM Strategy

- The intended target endpoint is SGLang on `localhost:3003`.
- Local check on 2026-03-18: no process is currently listening on port `3003`.
- The client must therefore:
  - use an OpenAI-compatible request schema
  - fail clearly when the endpoint is unavailable
  - keep timeout and retry logic isolated in one module

## Output Strategy

- Write a new augmented annotation file instead of modifying the original train/val/test JSON files.
- Default output target:
  - `dataset/commands/augmented_commands.json`
- Default resumable cache target:
  - `dataset/commands/augmented_commands.cache.jsonl`
- Default progress target for interruption recovery:
  - `dataset/commands/augmented_commands.progress.jsonl`
- Default visualization target:
  - `output_viz/`
- Each augmented record should include compatibility fields plus extra metadata. Minimum planned fields:
  - `t2c_img`
  - `image_id`
  - `command`
  - `bbox`
  - `2d_box`
  - synthetic IDs for `scene_token`, `sample_token`, `command_token`, `box_token`
  - detector metadata
  - Qwen prompt coordinate metadata

## Error Handling Requirements

- skip unreadable images
- skip images with empty detections
- handle API timeout / connection error / invalid response
- preserve partial results with resumable writes
- log per-image failures without stopping the whole job

## Task Checklist

- [x] Inspect dataset layout and current annotation schema
- [x] Inspect local notebook for coordinate normalization behavior
- [x] Verify local availability of core runtime dependencies
- [x] Verify status of the target local VLM endpoint
- [x] Implement requirements/task-tracking document
- [x] Implement detector abstraction and default detector backends
- [x] Implement coordinate conversion helpers
- [x] Implement Qwen API client
- [x] Implement pipeline runner
- [x] Implement dataset writer compatible with existing schema
- [x] Implement visualization script
- [x] Run local smoke test on available images
- [x] Add a Bash wrapper for easier cross-machine execution
- [x] Add a Chinese README documenting environment and deployment
- [x] Update this file with final decisions and residual risks

## Decision Log

- 2026-03-18: The pipeline will search both `dataset/images` and `dataset/image`, with `dataset/image` used in this workspace.
- 2026-03-18: Output annotations will preserve original compatibility via `command`, `t2c_img`, and `2d_box`, while also adding `bbox` in `xyxy`.
- 2026-03-18: Qwen box serialization will be configurable because the local notebook only confirms `0-1000` normalization, not a single authoritative box ordering.
- 2026-03-18: The detector layer will support a high-quality backend plus a no-weight fallback so implementation remains runnable offline.
- 2026-03-18: The local Qwen endpoint is currently unavailable on `127.0.0.1:3003`; the client must surface this clearly.
- 2026-03-18: The implemented package lives under `vg_pipeline/`, with runnable entry scripts under `scripts/`.
- 2026-03-18: The default no-weight detector backend is a heuristic region proposal detector built from Canny, Otsu masks, contour boxes, optional MSER, and NMS.
- 2026-03-18: The default high-quality detector backend is `grounding_dino`, but it requires a local/cached model path to be provided.
- 2026-03-18: The VLM request sends an image with the target box highlighted, plus pixel and normalized coordinate metadata, and explicitly tells the model not to mention the box.
- 2026-03-18: The VLM client now supports external OpenAI-compatible APIs via `--vlm-base-url`, `--vlm-model`, and `--vlm-api-key`.
- 2026-03-18: The generated referring expressions are constrained to English because the existing dataset prompts are English.
- 2026-03-18: After inspecting the original annotations, the target text style is not a dry object caption. It is usually a short spoken driving instruction or casual in-car dialogue, often imperative and colloquial.
- 2026-03-18: The VLM prompts were updated to explicitly prefer passenger-to-driver dialogue style, including natural words such as `that`, `there`, `please`, `we`, and other conversational phrasing when appropriate.
- 2026-03-18: Resumable writes are implemented via JSONL cache, then consolidated into a dataset-compatible JSON object with `commands` and `scene_tokens`.
- 2026-03-18: Interruption recovery is now tracked explicitly with a progress JSONL file. Images marked `completed` or `no_detections` are skipped on resume, while `partial` images are retried safely.
- 2026-03-18: Visualization is now written in real time to `output_viz/`. The default policy is `viz_every_n_images=1`, so each successfully annotated image gets an immediate aggregated preview.
- 2026-03-18: `python scripts/generate_vg_augmented_dataset.py ...` now bootstraps the project root into `sys.path`, so it can be run directly.
- 2026-03-18: Local smoke test result: the heuristic detector returned 33 proposals on `dataset/image/img_test_0.jpg`.
- 2026-03-18: Local smoke test result: when the VLM endpoint is unavailable, the pipeline exits cleanly and still writes an empty consolidated JSON.
- 2026-03-18: Local smoke test result: the visualization script successfully rendered a demo annotation to `/tmp/vg_viz_demo/img_test_0__demo1234.jpg`.
- 2026-03-18: External API verification result: `https://api.newcoin.top/v1/chat/completions` with model `qwen3.5-plus` accepts image input in OpenAI-compatible message format.
- 2026-03-18: Real one-sample pipeline test completed successfully against the external API.
- 2026-03-18: Real one-sample output JSON: `dataset/commands/sample_api_test_commands.json`.
- 2026-03-18: Real one-sample output cache: `dataset/commands/sample_api_test_commands.cache.jsonl`.
- 2026-03-18: Real one-sample visualization: `output_viz_api_sample/img_test_0__d91eb6d4.jpg`.
- 2026-03-18: Real one-sample generated prompt: `The white sedan driving in the right lane, positioned ahead of the camera and adjacent to the dashed white line separating the lanes.`
- 2026-03-18: Real one-sample selected box: `bbox=[936, 442, 1160, 576]`, `qwen_box_prompt_format=normalized_yxxy_1000`, `qwen_box_prompt_value=[491, 585, 640, 725]`.
- 2026-03-18: Real one-sample wall-clock runtime was about 47 seconds for one image and one object with the external API.
- 2026-03-18: After the dialogue-style prompt update, a new one-sample run generated: `Watch out for that white sedan in the right lane ahead of us.`
- 2026-03-18: Dialogue-style one-sample output JSON: `dataset/commands/sample_api_test_commands_dialogue.json`.
- 2026-03-18: Dialogue-style one-sample visualization: `output_viz_api_sample_dialogue/img_test_0__d91eb6d4.jpg`.
- 2026-03-18: After score filtering, `max_objects_per_image=n` means deterministically sampling `k` from `1..n` for each image, then taking the top `k` detections by confidence, so any image with valid detections will produce at least one annotation.
- 2026-03-18: Image traversal now supports split-aware ratio scheduling. Default order mode is `split_ratio`, with `8 train : 1 test : 1 val` per cycle when enough remaining images exist.
- 2026-03-18: A unified minimum detection-score filter is now enforced before annotation. Default `min_detection_score=0.5`, and only detections with `score >= threshold` are allowed into the labeling stage.
- 2026-03-18: If an image has detections but none pass the score threshold, it is recorded in progress as `below_score_threshold` and skipped on resume.
- 2026-03-18: Local validation result: after score filtering, the pipeline uses deterministic per-image random `k` sampling and then keeps the highest-confidence `top-k` detections.
- 2026-03-18: Local validation result: a failed VLM run now writes progress like `{\"image_name\": \"img_test_0.jpg\", \"status\": \"partial\", ...}` to the progress JSONL, confirming interruption recovery state is persisted.
- 2026-03-18: Local validation result: on `img_test_0.jpg`, heuristic detections changed from `33` total at threshold `0.0` to `22` at threshold `0.5`, `2` at threshold `0.55`, and `0` at threshold `0.6`.
- 2026-03-18: Added a Bash wrapper entrypoint at `run_vg_pipeline.sh` so the pipeline can be configured mostly through environment variables on other machines.
- 2026-03-18: Added a Chinese deployment and environment guide at `README_VG_PIPELINE_zh.md`, covering dependencies, environment variables, resume behavior, and migration notes.
- 2026-03-18: `run_vg_pipeline.sh` has been marked executable with `chmod +x`.
- 2026-03-18: The Bash wrapper now includes a `--wrapper-help` mode that documents the shell-level environment variables and common startup examples directly from `run_vg_pipeline.sh`.
- 2026-03-18: `viz_every_n_images` remains configurable, but its default has been changed to `1` so previews are written immediately for each newly annotated image.
- 2026-03-18: The wrapper and README now expose `MAX_IMAGES` as the knob for total image sample count during testing and batch runs.
- 2026-03-18: Resume handling for visualization now also reads cached records, so if a run is interrupted after cache write but before preview/progress write, the next run can reconstruct and save the missing image preview.
- 2026-03-18: Running first with `max_images=500` and then rerunning without `max_images` is now an explicitly documented continuation path; already completed samples will still be skipped on resume as long as cache/progress/output files remain the same.
- 2026-03-18: The VLM client detects quota-exhaustion responses explicitly, and the pipeline now pauses on any surfaced VLM API error instead of continuing to process later samples.
- 2026-03-18: On VLM API error, the pipeline writes `paused_vlm_error` progress, persists a pause-state JSON file, consolidates current results, exits early, and can be resumed later by rerunning the same command.
- 2026-03-18: Consolidation now writes both a combined JSON file and split-specific JSON files for `train`, `val`, and `test`, so downstream training can consume per-split outputs directly.
- 2026-03-18: Final outputs now also write JSONL siblings for the combined dataset and for each split, while keeping JSON outputs for compatibility.
- 2026-03-18: The heuristic detector was tightened to reject large border-touching background chunks and low road-surface paint bands, because preview inspection showed many non-object regions being annotated.
- 2026-03-18: The VLM prompt now supports explicit non-object rejection via `SKIP_NON_OBJECT`, and the pipeline drops those candidates instead of writing bad annotations.
- 2026-03-18: The manual dialogue style rotation has been removed. The VLM is now only reminded to stay conversational and driving-scene oriented, without any fixed template family or hand-authored opening bias.
- 2026-03-18: Existing cached annotations are not automatically rewritten when prompting policy improves; evaluating the new behavior requires either new output/cache paths or a fresh run without reusing the old cache contents.
- 2026-03-18: The preferred detector backend has been switched to `grounding_dino`, with automatic resolution of a local cached `IDEA-Research/grounding-dino-base` snapshot when available.
- 2026-03-18: `GroundingDinoDetector` now performs object-only post-filtering before score ranking: returned labels are canonicalized against the dataset-derived object vocabulary, obvious background terms are rejected, and large top/edge-touching boxes are filtered as likely loose background regions.
- 2026-03-18: An official driving-scene replacement path exists in OpenMMLab: `MMDetection3D` ships `configs/nuimages` baselines (Mask R-CNN, Cascade Mask R-CNN, HTC) trained on the road-scene `nuImages` dataset, which is more suitable for this pipeline's 2D traffic-object mining than generic open-vocabulary grounding.
- 2026-03-18: The detector integration has now been switched to a new default backend `mmdet_nuimages`, implemented via OpenMMLab `mmdet` inference over `nuImages` 2D configs/checkpoints, while keeping `grounding_dino` and `heuristic` as fallbacks.
- 2026-03-18: `mmdet_nuimages` requires explicit MMDetection config/checkpoint inputs unless a local `mmdetection` or `mmdetection3d` clone already provides a default `configs/nuimages/*.py` path.
- 2026-03-18: Installed local OpenMMLab runtime in `/home/shm/document/myenv` with `mmdet==3.3.0`, `mmengine==0.10.7`, and compiled `mmcv==2.1.0`; `mmcv-lite` alone was insufficient because `mmdet.apis` required `mmcv._ext`.
- 2026-03-18: Cloned the official repository to `third_party/mmdetection3d` and downloaded the official `nuImages` checkpoint to `models/mmdet_nuimages/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth`.
- 2026-03-18: The selected official traffic-scene detector is `configs/nuimages/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py` plus checkpoint `cascade_mask_rcnn_r50_fpn_coco-20e_1x_nuim_20201009_124158-ad0540e3.pth`.
- 2026-03-18: Because the official `nuImages` config targets older MMDetection APIs, `MMDetNuImagesDetector` now applies a compatibility shim at load time: it strips deprecated `pretrained`, injects a modern `DetDataPreprocessor`, and replaces the legacy test pipeline with a minimal MMDetection 3.x inference pipeline.
- 2026-03-18: Local validation result: the official `mmdet_nuimages` backend now runs successfully on `dataset/image/img_test_0.jpg` and returned `car 1.000 (988, 467, 1135, 570)`.
- 2026-03-18: The next live sample run should use isolated `sample_*` output/cache/progress files and a dedicated preview directory, and should target `dataset/image/img_train_1.jpg` with `max_objects_per_image=1` so deterministic k-sampling keeps the detected object.
- 2026-03-18: Visualization has been adjusted so every successfully annotated image immediately overwrites `output_viz/test_img.png` with the latest preview, while the existing periodic named previews remain available.
- 2026-03-18: A live one-image sample run against the external `qwen3.5-plus` API completed successfully on `dataset/image/img_train_1.jpg`, producing bbox `[801, 470, 939, 534]`, prompt `Watch out for that bright pink sedan driving further up the road.`, and an immediate preview at `output_viz/test_img.png`.

## Open Risks

- Real detection quality depends on available detector weights.
- Real VLM generation quality depends on the selected external or local model, and request latency can be high even for one object.
- Box-order ambiguity for Qwen grounding must be handled by configuration, logging, and visualization rather than silent assumptions.
- Because `127.0.0.1:3003` is not reachable in the current environment, true end-to-end generation with the originally requested local `Qwen2.5-VL-32B-Instruct` service has still not been validated yet.
