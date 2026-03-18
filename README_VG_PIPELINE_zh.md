# Visual Grounding 标注扩充 Pipeline 使用说明

## 1. 项目作用

这个项目用于自动扩充 Visual Grounding 数据集标注。

流程包括：

- 遍历图像目录
- 执行目标检测
- 根据检测框筛选候选目标
- 调用多模态大模型生成口语化、对话式、适合驾驶场景的数据描述
- 保存兼容原数据格式的增强标注
- 生成可视化审核图

当前主入口脚本：

- [run_vg_pipeline.sh](/home/shm/document/exp/DCAI_2/run_vg_pipeline.sh)
- [generate_vg_augmented_dataset.py](/home/shm/document/exp/DCAI_2/scripts/generate_vg_augmented_dataset.py)

## 2. 目录要求

默认数据目录是：

```text
dataset/
  image/ 或 images/
  commands/
```

脚本兼容以下两种图片目录名：

- `dataset/image`
- `dataset/images`

标注目录默认是：

- `dataset/commands`

## 3. 环境要求

建议环境：

- Linux / macOS
- Bash 4+
- Python 3.10 及以上

基础依赖：

- `requests`
- `Pillow`
- `tqdm`
- `numpy`
- `opencv-python`

如果要使用 `mmdet_nuimages` 检测后端，还需要：

- `torch`
- `mmengine`
- `mmcv`
- `mmdet`

如果你使用的是 `MMDetection3D` 仓库里的 `nuImages` 配置，还需要本地存在对应的 config 和 checkpoint。

如果要使用 `grounding_dino` 检测后端，还需要：

- `torch`
- `transformers`

建议先创建虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install requests pillow tqdm numpy opencv-python
```

如果你要使用 `mmdet_nuimages`：

```bash
pip install torch mmengine mmcv mmdet
```

如果你要使用 `grounding_dino`：

```bash
pip install torch transformers
```

## 4. 支持的检测后端

### 4.1 heuristic

优点：

- 不依赖额外权重
- 可以直接跑通流程

缺点：

- 检测质量一般
- 更适合作为调试、联调和环境验收

### 4.2 mmdet_nuimages

优点：

- 更贴近驾驶交通场景
- 更适合做稳定的 2D 交通目标挖掘
- 默认推荐后端已经切到这一条线

缺点：

- 需要安装 OpenMMLab 检测依赖
- 需要显式提供 `nuImages` config 和 checkpoint

### 4.3 grounding_dino

优点：

- 更适合正式标注扩充
- 支持开放词汇检测
- 可以作为无现成交通场景模型时的备选

缺点：

- 需要额外模型权重或可访问的模型目录

## 5. 大模型接口配置

脚本支持本地 OpenAI 兼容接口，也支持外部 OpenAI 兼容接口。

默认值：

- `VLM_BASE_URL=http://127.0.0.1:3003/v1`
- `VLM_MODEL=Qwen2.5-VL-32B-Instruct`

如果使用外部接口，例如：

```bash
export VLM_BASE_URL="https://api.newcoin.top/v1"
export VLM_MODEL="qwen3.5-plus"
export OPENAI_API_KEY="你的密钥"
```

脚本会优先读取：

- `VLM_API_KEY`
- 或 `OPENAI_API_KEY`

## 6. 运行脚本

先给脚本执行权限：

```bash
chmod +x run_vg_pipeline.sh
```

### 6.1 最简单运行

```bash
./run_vg_pipeline.sh
```

说明：

- 现在默认检测后端是 `mmdet_nuimages`
- 因此正式运行前，建议先设置 `DETECTOR_MODEL` 和 `DETECTOR_CHECKPOINT`
- 如果你已经按当前仓库默认方式安装完成，脚本会自动优先使用：
  - `third_party/mmdetection3d/configs/nuimages/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py`
  - `models/mmdet_nuimages/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth`

### 6.2 使用外部 API 运行

```bash
export VLM_BASE_URL="https://api.newcoin.top/v1"
export VLM_MODEL="qwen3.5-plus"
export OPENAI_API_KEY="你的密钥"

./run_vg_pipeline.sh
```

### 6.3 指定每张图最多 3 个目标，检测分数阈值 0.55

```bash
DETECTOR_BACKEND=mmdet_nuimages \
DETECTOR_MODEL=/path/to/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py \
DETECTOR_CHECKPOINT=/path/to/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth \
MAX_OBJECTS_PER_IMAGE=3 \
MIN_DETECTION_SCORE=0.55 \
./run_vg_pipeline.sh
```

### 6.4 只跑前 20 张图做测试

```bash
MAX_IMAGES=20 ./run_vg_pipeline.sh
```

如果你先跑：

```bash
MAX_IMAGES=500 ./run_vg_pipeline.sh
```

后面想继续跑完整个数据集，直接再次运行同一套配置，但不要再传 `MAX_IMAGES` 即可。

如果你之前是 `export MAX_IMAGES=500`，记得先执行：

```bash
unset MAX_IMAGES
```

然后再跑：

```bash
./run_vg_pipeline.sh
```

这样会基于已有的缓存和进度文件继续跑，已经完成的样本会自动跳过。

### 6.5 每张成功标注图实时保存可视化

```bash
VIZ_EVERY_N_IMAGES=1 ./run_vg_pipeline.sh
```

### 6.6 使用 MMDetection nuImages 后端

```bash
DETECTOR_BACKEND=mmdet_nuimages \
DETECTOR_MODEL=/path/to/cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim.py \
DETECTOR_CHECKPOINT=/path/to/cascade-mask-rcnn_r50_fpn_coco-20e_1x_nuim.pth \
./run_vg_pipeline.sh
```

推荐优先尝试的官方 `nuImages` 2D 模型：

- `cascade-mask-rcnn_r50_fpn_coco-20e-1x_nuim`
- `htc_r50_fpn_coco-20e-1x_nuim`

### 6.7 使用 Grounding DINO

```bash
DETECTOR_BACKEND=grounding_dino \
DETECTOR_MODEL=/path/to/your/grounding-dino-model \
./run_vg_pipeline.sh
```

如果当前机器已经有本地 Hugging Face 缓存，可以直接不传 `DETECTOR_MODEL`，脚本会优先自动寻找本地 `grounding-dino-base` snapshot。

## 7. 关键参数说明

### 7.1 `MAX_OBJECTS_PER_IMAGE`

含义：

- 每张图最多允许进入标注的目标数量上限 `n`

实际逻辑：

1. 先做目标检测
2. 过滤掉 `score < MIN_DETECTION_SCORE` 的框
3. 在 `1..n` 范围内，为每张图确定性随机采样一个 `k`
4. 取这张图里置信度最高的 `top-k` 个框进入标注

因此如果：

```bash
MAX_OBJECTS_PER_IMAGE=3
```

那么每张图最终可能标注：

- 1 个
- 2 个
- 3 个

但是一旦确定了 `k`，一定取最高分的前 `k` 个框。

### 7.2 `MIN_DETECTION_SCORE`

含义：

- 最小检测置信度阈值

只有：

```text
score >= MIN_DETECTION_SCORE
```

的框才会进入后续标注阶段。

默认值：

```bash
MIN_DETECTION_SCORE=0.5
```

### 7.3 `IMAGE_ORDER`

支持：

- `split_ratio`
- `sorted`

默认：

```bash
IMAGE_ORDER=split_ratio
```

### 7.4 `MAX_IMAGES`

含义：

- 总共最多处理多少张图

例如：

```bash
MAX_IMAGES=500
```

表示只处理排序后的前 `500` 张图，适合先做小规模抽样测试。

### 7.5 `TRAIN_PER_CYCLE / TEST_PER_CYCLE / VAL_PER_CYCLE`

默认顺序策略是：

- 每 8 张 train
- 跑 1 张 test
- 再跑 1 张 val

也就是：

```bash
TRAIN_PER_CYCLE=8
TEST_PER_CYCLE=1
VAL_PER_CYCLE=1
```

这个混排只有在图像文件名里能识别出 `train / test / val` 时才有效，例如：

- `img_train_12.jpg`
- `img_test_3.jpg`
- `img_val_5.jpg`

## 8. 输出文件

默认输出：

- 总增强标注 JSON：
  - `dataset/commands/augmented_commands.json`
- 总增强标注 JSONL：
  - `dataset/commands/augmented_commands.jsonl`
- 按 split 拆分的增强标注 JSON：
  - `dataset/commands/augmented_train_commands.json`
  - `dataset/commands/augmented_val_commands.json`
  - `dataset/commands/augmented_test_commands.json`
- 按 split 拆分的增强标注 JSONL：
  - `dataset/commands/augmented_train_commands.jsonl`
  - `dataset/commands/augmented_val_commands.jsonl`
  - `dataset/commands/augmented_test_commands.jsonl`
- 逐条缓存：
  - `dataset/commands/augmented_commands.cache.jsonl`
- 断点续跑进度：
  - `dataset/commands/augmented_commands.progress.jsonl`
- 可视化输出目录：
  - `output_viz/`

## 9. 中断恢复

这个项目支持中断续跑。

进度文件会记录每张图的处理状态，例如：

- `completed`
- `partial`
- `no_detections`
- `below_score_threshold`

恢复逻辑：

- `completed`：下次运行直接跳过
- `no_detections`：下次运行直接跳过
- `below_score_threshold`：下次运行直接跳过
- `partial`：下次运行会继续补跑

因此大规模运行时，不需要每次从头开始。

如果你先跑了前 `500` 张图，后面想继续全量，只要：

- 保持同一个输出文件
- 保持同一个缓存文件
- 保持同一个进度文件
- 不要打开 `NO_RESUME=1`
- 最好保持相同的 `IMAGE_ORDER`、`TRAIN_PER_CYCLE`、`TEST_PER_CYCLE`、`VAL_PER_CYCLE`、`SEED`

然后去掉 `MAX_IMAGES` 再次运行即可。

如果你想强制从头跑：

```bash
NO_RESUME=1 ./run_vg_pipeline.sh
```

## 10. 可视化

默认会把刚成功标注好的图实时写到可视化目录。

当前默认策略是：

- 按图像顺序处理
- 默认 `VIZ_EVERY_N_IMAGES=1`
- 也就是每张成功标注的图，都会立刻保存 `1` 张聚合预览图
- 一张被抽中的图只输出 `1` 张聚合预览图
- 这张图里所有成功标注的框和文本都会画在同一张图上

输出目录：

- `output_viz/`

如果你想改成每 `20` 张图只保存 `1` 张：

```bash
VIZ_EVERY_N_IMAGES=20 ./run_vg_pipeline.sh
```

如果你想保持“每张有结果的图都实时保存”：

```bash
VIZ_EVERY_N_IMAGES=1 ./run_vg_pipeline.sh
```

如果不想保存可视化：

```bash
NO_VIZ=1 ./run_vg_pipeline.sh
```

如果不想把高亮框叠加到发给模型的图像上：

```bash
NO_BOX_OVERLAY=1 ./run_vg_pipeline.sh
```

## 10.1 API 返回错误时的自动暂停

现在只要 VLM 接口返回错误，pipeline 就会自动暂停。

包括但不限于：

- `insufficient_quota`
- `quota exceeded`
- 余额不足
- 额度用尽
- 其他 VLM API 错误响应

这样的错误，pipeline 会自动：

- 停止继续请求新的样本
- 保留当前已经写入的缓存、进度和可视化
- 在 `dataset/commands/augmented_commands.paused.json` 写入暂停状态

默认暂停状态文件也可以通过环境变量覆盖：

```bash
PAUSE_STATE_JSON=/path/to/custom_pause.json ./run_vg_pipeline.sh
```

补额度或者确认接口恢复后，直接再次运行同一条命令即可继续断点恢复。

## 11. 在别的机器部署时怎么迁移

最少需要复制这些内容：

- `vg_pipeline/`
- `scripts/`
- `run_vg_pipeline.sh`
- `README_VG_PIPELINE_zh.md`

如果你的数据集目录结构不同，只需要修改：

- `DATASET_ROOT`
- 或者显式传 `IMAGES_DIR` / `COMMANDS_DIR`

例如：

```bash
DATASET_ROOT=/data/my_vg_dataset ./run_vg_pipeline.sh
```

或者：

```bash
IMAGES_DIR=/data/my_vg_dataset/images \
COMMANDS_DIR=/data/my_vg_dataset/commands \
./run_vg_pipeline.sh
```

## 12. 推荐的全量运行示例

如果你只想控制总共处理多少张图：

```bash
MAX_IMAGES=500 ./run_vg_pipeline.sh
```

如果运行中断，而缓存里的标注记录已经写入但进度还没来得及更新，下一次恢复时会自动补写该图的可视化预览，不需要手工处理。

如果你要跑整个 `image` 文件夹，并使用外部多模态接口：

```bash
export VLM_BASE_URL="https://api.newcoin.top/v1"
export VLM_MODEL="qwen3.5-plus"
export OPENAI_API_KEY="你的密钥"

MAX_OBJECTS_PER_IMAGE=3 \
MIN_DETECTION_SCORE=0.55 \
VIZ_EVERY_N_IMAGES=1 \
IMAGE_ORDER=split_ratio \
TRAIN_PER_CYCLE=8 \
TEST_PER_CYCLE=1 \
VAL_PER_CYCLE=1 \
./run_vg_pipeline.sh
```

## 13. 额外说明

当前文本风格已经改成更贴近原始数据集的驾驶场景口语句子，而不是单纯的书面描述。

生成文本更偏：

- 车内对话
- 乘客对司机的指令
- 简短、自然、口语化

如果你后续想继续细化风格，可以再改：

- `vg_pipeline/qwen_client.py`

其中主要看：

- `DEFAULT_SYSTEM_PROMPT`
- `_build_user_prompt(...)`
