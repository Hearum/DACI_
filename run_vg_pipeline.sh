#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_MMDET_CONFIG="${PROJECT_ROOT}/third_party/mmdetection3d/configs/nuimages/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py"
DEFAULT_MMDET_CHECKPOINT="${PROJECT_ROOT}/models/mmdet_nuimages/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth"

show_wrapper_help() {
  cat <<'EOF'
Visual Grounding 标注扩充启动脚本

用法:
  ./run_vg_pipeline.sh [Python 脚本参数]
  ./run_vg_pipeline.sh --wrapper-help

常用环境变量:
  PYTHON_BIN               Python 可执行文件, 默认: python
  DATASET_ROOT             数据集根目录, 默认: ./dataset
  IMAGES_DIR               显式指定图片目录
  COMMANDS_DIR             显式指定标注目录
  OUTPUT_JSON              合并后的输出 JSON
  CACHE_JSONL              逐条缓存文件
  PROGRESS_JSONL           断点续跑进度文件
  PAUSE_STATE_JSON         VLM API 返回错误时写入的暂停状态文件
  VIZ_DIR                  可视化输出目录
  DETECTOR_BACKEND         heuristic、grounding_dino 或 mmdet_nuimages, 默认: mmdet_nuimages
  DETECTOR_MODEL           检测器模型配置路径/名称; 对 mmdet_nuimages 应传 nuImages config
  DETECTOR_CHECKPOINT      检测器权重路径; 对 mmdet_nuimages 推荐显式提供
  MPLCONFIGDIR             matplotlib 缓存目录; 默认写到项目内 .cache/matplotlib
  MAX_OBJECTS_PER_IMAGE    每图最大候选目标数上限 n
  MIN_DETECTION_SCORE      最小检测置信度阈值
  IMAGE_ORDER              split_ratio 或 sorted
  TRAIN_PER_CYCLE          混排时每轮 train 数
  TEST_PER_CYCLE           混排时每轮 test 数
  VAL_PER_CYCLE            混排时每轮 val 数
  VLM_BASE_URL             OpenAI 兼容接口地址
  VLM_MODEL                多模态模型名
  VLM_API_KEY              接口密钥, 未设置时回退到 OPENAI_API_KEY
  MAX_IMAGES               总共最多处理多少张图
  NO_RESUME=1              禁用断点续跑
  NO_VIZ=1                 禁用可视化输出
  VIZ_EVERY_N_IMAGES       每 N 张图保存 1 张聚合可视化, 默认: 1, 即每张成功图实时写入
  NO_BOX_OVERLAY=1         发给模型时不叠加框高亮

示例:
  cd /home/shm/document/exp/DCAI_2

  VLM_BASE_URL="https://api.newcoin.top/v1" \
  VLM_MODEL="qwen3.5-plus" \
  OPENAI_API_KEY="你的密钥" \
  DETECTOR_BACKEND="mmdet_nuimages" \
  DETECTOR_MODEL="/home/shm/document/exp/DCAI_2/third_party/mmdetection3d/configs/nuimages/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py" \
  DETECTOR_CHECKPOINT="/home/shm/document/exp/DCAI_2/models/mmdet_nuimages/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth" \
  MAX_IMAGES=500 \
  VIZ_EVERY_N_IMAGES=1 \
  MAX_OBJECTS_PER_IMAGE=3 \
  MIN_DETECTION_SCORE=0.55 \
  IMAGE_ORDER=split_ratio \
  TRAIN_PER_CYCLE=8 \
  TEST_PER_CYCLE=1 \
  VAL_PER_CYCLE=1 \
  ./run_vg_pipeline.sh

  unset MAX_IMAGES

  然后直接重跑：
  unset MAX_IMAGES
  
  cd /home/shm/document/exp/DCAI_2
  MAX_IMAGES=10

  PYTHON_BIN=/home/shm/document/myenv/bin/python \
  VLM_BASE_URL="https://api.newcoin.top/v1" \
  VLM_MODEL="qwen3.5-plus" \
  OPENAI_API_KEY="K26FjBmnmvuHw9UvFDQtV3TH1zDlxZwTgPmBib7nye2SsXMO"  \
  DETECTOR_BACKEND="mmdet_nuimages" \
  DETECTOR_MODEL="/home/shm/document/exp/DCAI_2/third_party/mmdetection3d/configs/nuimages/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py" \
  DETECTOR_CHECKPOINT="/home/shm/document/exp/DCAI_2/models/mmdet_nuimages/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth" \
  MAX_OBJECTS_PER_IMAGE=3 \
  MIN_DETECTION_SCORE=0.55 \
  IMAGE_ORDER=split_ratio \
  TRAIN_PER_CYCLE=8 \
  TEST_PER_CYCLE=1 \
  VAL_PER_CYCLE=1 \
  VIZ_EVERY_N_IMAGES=1 \
  ./run_vg_pipeline.sh


  VLM_BASE_URL="https://api.newcoin.top/v1" \
  VLM_MODEL="qwen3.5-plus" \
  OPENAI_API_KEY="K26FjBmnmvuHw9UvFDQtV3TH1zDlxZwTgPmBib7nye2SsXMO" \
  DETECTOR_BACKEND="mmdet_nuimages" \
  DETECTOR_MODEL="/home/shm/document/exp/DCAI_2/third_party/mmdetection3d/configs/nuimages/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py" \
  DETECTOR_CHECKPOINT="/home/shm/document/exp/DCAI_2/models/mmdet_nuimages/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth" \
  MAX_OBJECTS_PER_IMAGE=3 \
  MIN_DETECTION_SCORE=0.55 \
  IMAGE_ORDER=split_ratio \
  TRAIN_PER_CYCLE=8 \
  TEST_PER_CYCLE=1 \
  VAL_PER_CYCLE=1 \
  ./run_vg_pipeline.sh
EOF
}

if [[ "${1:-}" == "--wrapper-help" ]]; then
  show_wrapper_help
  exit 0
fi

DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/dataset}"
IMAGES_DIR="${IMAGES_DIR:-}"
COMMANDS_DIR="${COMMANDS_DIR:-}"

OUTPUT_JSON="${OUTPUT_JSON:-${DATASET_ROOT}/commands/augmented_commands.json}"
CACHE_JSONL="${CACHE_JSONL:-${DATASET_ROOT}/commands/augmented_commands.cache.jsonl}"
PROGRESS_JSONL="${PROGRESS_JSONL:-${DATASET_ROOT}/commands/augmented_commands.progress.jsonl}"
PAUSE_STATE_JSON="${PAUSE_STATE_JSON:-${DATASET_ROOT}/commands/augmented_commands.paused.json}"
VIZ_DIR="${VIZ_DIR:-${PROJECT_ROOT}/output_viz}"

DETECTOR_BACKEND="${DETECTOR_BACKEND:-mmdet_nuimages}"
if [[ -f "${DEFAULT_MMDET_CONFIG}" ]]; then
  DETECTOR_MODEL="${DETECTOR_MODEL:-${DEFAULT_MMDET_CONFIG}}"
else
  DETECTOR_MODEL="${DETECTOR_MODEL:-}"
fi
if [[ -f "${DEFAULT_MMDET_CHECKPOINT}" ]]; then
  DETECTOR_CHECKPOINT="${DETECTOR_CHECKPOINT:-${DEFAULT_MMDET_CHECKPOINT}}"
else
  DETECTOR_CHECKPOINT="${DETECTOR_CHECKPOINT:-}"
fi
MAX_OBJECTS_PER_IMAGE="${MAX_OBJECTS_PER_IMAGE:-3}"
MIN_BOX_AREA_RATIO="${MIN_BOX_AREA_RATIO:-0.002}"
MAX_BOX_AREA_RATIO="${MAX_BOX_AREA_RATIO:-0.6}"
MIN_DETECTION_SCORE="${MIN_DETECTION_SCORE:-0.5}"

IMAGE_ORDER="${IMAGE_ORDER:-split_ratio}"
TRAIN_PER_CYCLE="${TRAIN_PER_CYCLE:-8}"
TEST_PER_CYCLE="${TEST_PER_CYCLE:-1}"
VAL_PER_CYCLE="${VAL_PER_CYCLE:-1}"

QWEN_BOX_PROMPT_FORMAT="${QWEN_BOX_PROMPT_FORMAT:-normalized_yxxy_1000}"
VLM_BASE_URL="${VLM_BASE_URL:-http://127.0.0.1:3003/v1}"
VLM_MODEL="${VLM_MODEL:-Qwen2.5-VL-32B-Instruct}"
VLM_API_KEY="${VLM_API_KEY:-${OPENAI_API_KEY:-}}"

TIMEOUT="${TIMEOUT:-120}"
MAX_RETRIES="${MAX_RETRIES:-1}"
SEED="${SEED:-7}"
MAX_IMAGES="${MAX_IMAGES:-}"
VIZ_EVERY_N_IMAGES="${VIZ_EVERY_N_IMAGES:-1}"

NO_RESUME="${NO_RESUME:-0}"
NO_VIZ="${NO_VIZ:-0}"
NO_BOX_OVERLAY="${NO_BOX_OVERLAY:-0}"
MPLCONFIGDIR="${MPLCONFIGDIR:-${PROJECT_ROOT}/.cache/matplotlib}"
mkdir -p "${MPLCONFIGDIR}"
export MPLCONFIGDIR

ARGS=(
  "${PROJECT_ROOT}/scripts/generate_vg_augmented_dataset.py"
  "--dataset-root" "${DATASET_ROOT}"
  "--output-json" "${OUTPUT_JSON}"
  "--cache-jsonl" "${CACHE_JSONL}"
  "--progress-jsonl" "${PROGRESS_JSONL}"
  "--pause-state-json" "${PAUSE_STATE_JSON}"
  "--viz-dir" "${VIZ_DIR}"
  "--detector-backend" "${DETECTOR_BACKEND}"
  "--max-objects-per-image" "${MAX_OBJECTS_PER_IMAGE}"
  "--min-box-area-ratio" "${MIN_BOX_AREA_RATIO}"
  "--max-box-area-ratio" "${MAX_BOX_AREA_RATIO}"
  "--min-detection-score" "${MIN_DETECTION_SCORE}"
  "--image-order" "${IMAGE_ORDER}"
  "--train-per-cycle" "${TRAIN_PER_CYCLE}"
  "--test-per-cycle" "${TEST_PER_CYCLE}"
  "--val-per-cycle" "${VAL_PER_CYCLE}"
  "--qwen-box-prompt-format" "${QWEN_BOX_PROMPT_FORMAT}"
  "--vlm-base-url" "${VLM_BASE_URL}"
  "--vlm-model" "${VLM_MODEL}"
  "--timeout" "${TIMEOUT}"
  "--max-retries" "${MAX_RETRIES}"
  "--seed" "${SEED}"
  "--viz-every-n-images" "${VIZ_EVERY_N_IMAGES}"
)

if [[ -n "${IMAGES_DIR}" ]]; then
  ARGS+=("--images-dir" "${IMAGES_DIR}")
fi

if [[ -n "${COMMANDS_DIR}" ]]; then
  ARGS+=("--commands-dir" "${COMMANDS_DIR}")
fi

if [[ -n "${DETECTOR_MODEL}" ]]; then
  ARGS+=("--detector-model" "${DETECTOR_MODEL}")
fi

if [[ -n "${DETECTOR_CHECKPOINT}" ]]; then
  ARGS+=("--detector-checkpoint" "${DETECTOR_CHECKPOINT}")
fi

if [[ -n "${VLM_API_KEY}" ]]; then
  ARGS+=("--vlm-api-key" "${VLM_API_KEY}")
fi

if [[ -n "${MAX_IMAGES}" ]]; then
  ARGS+=("--max-images" "${MAX_IMAGES}")
fi

if [[ "${NO_RESUME}" == "1" ]]; then
  ARGS+=("--no-resume")
fi

if [[ "${NO_VIZ}" == "1" ]]; then
  ARGS+=("--no-viz")
fi

if [[ "${NO_BOX_OVERLAY}" == "1" ]]; then
  ARGS+=("--no-box-overlay")
fi

echo "Project root: ${PROJECT_ROOT}"
echo "Dataset root: ${DATASET_ROOT}"
echo "Detector backend: ${DETECTOR_BACKEND}"
echo "VLM base URL: ${VLM_BASE_URL}"
echo "VLM model: ${VLM_MODEL}"
echo "Output JSON: ${OUTPUT_JSON}"
echo "Progress JSONL: ${PROGRESS_JSONL}"
echo "Pause State JSON: ${PAUSE_STATE_JSON}"

exec "${PYTHON_BIN}" "${ARGS[@]}" "$@"
