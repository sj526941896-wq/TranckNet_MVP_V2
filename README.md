# 🎾 TrackNet 网球自动标注平台

上传网球视频 → TrackNet 预标注 → 人工修正 → 导出标准格式。  
**支持两种模式**: 浏览器交互 (Gradio) + CLI 批量 (跑在 5080 上)。

> **当前状态**: ✅ MVP + TrackNetV2 真实推理已集成 (自动 fallback 到 mock)

---

## 快速开始

### 1. 安装

```bash
cd tracknet-labeler
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 基础依赖
pip install -r requirements.txt

# PyTorch (按你的机器选)
# M3 (MPS):  pip install torch torchvision
# AMD 5600 (CPU): pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 5080 (CUDA):  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 2. 下载 TrackNet 权重 (一次性, ~45MB)

```bash
python tracknet/download_weights.py
# 自动从 GitHub 拉 ChgygLin/TrackNetV2-pytorch 的 track.pt
# 失败就手动: 浏览器打开 https://github.com/ChgygLin/TrackNetV2-pytorch/raw/main/tf2torch/track.pt
# 保存到 tracknet/weights/track.pt
```

### 3. 启动 UI

```bash
python app.py
# 浏览器打开 http://localhost:7860
```

### 4. 批量跑 (远程 5080 上)

```bash
python batch.py /path/to/videos/ --fps 10
# 跑完 JSONL 在 labels/ 下,拉回本地用 UI 加载继续人工修
```

---

## 工作流

```
┌──────────────────────────────────────────────────────┐
│  1. 上传视频                                          │
│  2. 选抽帧率 (默认 10fps, AMD 5600 友好)              │
│  3. 抽帧 + 自动预标注 (TrackNet 真实推理 / Mock 兜底)   │
│  4. 浏览器里看图, 勾"编辑模式" → 点击修位置           │
│  5. 翻帧: 上一帧/下一帧/拖滑块                         │
│  6. 标记不可见 (球出画时)                              │
│  7. ⚡ 批量预标注 (对所有未标注帧跑 TrackNet)            │
│  8. 导出 JSON 或 YOLO 格式                            │
└──────────────────────────────────────────────────────┘
```

---

## 文件结构

```
tracknet-labeler/
├── app.py                 # Gradio UI 入口
├── batch.py               # CLI 批量入口
├── core/
│   ├── video.py          # 抽帧、视频信息
│   ├── labels.py         # JSONL 持久化
│   ├── predict.py        # 预标注接口 (mock + 工厂)
│   └── export.py         # JSON / YOLO 导出
├── tracknet/              # TrackNetV2 真实推理
│   ├── model.py          # PyTorch 模型 (VGG16 + UNet 解码器)
│   ├── preannotator.py   # 预处理 + 推理 + 后处理
│   ├── download_weights.py  # 权重下载脚本
│   └── weights/
│       └── track.pt      # 预训练权重 (用户下载)
├── data/                  # 抽出的帧 (按视频分子目录)
├── labels/                # JSONL 标注 (按视频名)
├── output/                # 导出结果
├── tests/
│   ├── test_integration.py  # 12 个核心测试
│   └── smoke_test.py       # 装好依赖后验证全流程
└── requirements.txt
```

---

## 自动选择后端

`get_pre_annotator(force="auto")` 工作流：

```
有 track.pt  + 装了 torch  →  TrackNetPreAnnotator (真实推理)
否则                         →  MockPreAnnotator  (sine 曲线动点)
```

强制模式:
```python
from core.predict import get_pre_annotator
get_pre_annotator(force="mock")      # 强制 mock
get_pre_annotator(force="tracknet")  # 强制 TrackNet (权重不在会抛错)
```

---

## 三种推理后端自动适配

```python
# tracknet/preannotator.py
def get_device(prefer="auto"):
    if torch.cuda.is_available():      return "cuda"  # 5080
    elif torch.backends.mps.is_available():  return "mps"  # M3
    else: return "cpu"  # AMD 5600
```

| 后端 | 单帧推理 | 10fps 1 小时视频 (3.6 万帧) |
|---|---|---|
| RTX 5080 (CUDA) | ~10ms | ~6 分钟 |
| Mac mini M3 (MPS) | ~50ms | ~30 分钟 |
| AMD 5600 (CPU) | ~150ms | ~1.5 小时 |

> 短交互用 CPU 即可; 长视频批量建议在 5080 上跑 `batch.py`。

---

## 标注格式 (内部)

每行一条 JSON, 写到 `labels/<video_name>.jsonl`:

```json
{"frame_id": 0, "x": 412.5, "y": 287.3, "visible": 1, "confidence": 0.92, "modified": true}
```

| 字段 | 含义 |
|---|---|
| `frame_id` | 在抽帧序列中的索引 (0-based) |
| `x, y` | 像素坐标 |
| `visible` | 1 = 球可见, 0 = 不可见/跳过 |
| `confidence` | 预标注置信度 (0~1) |
| `modified` | 是否被人工修改过 |

---

## 导出格式

### JSON (`output/<video>.json`)

```json
{
  "schema_version": 1,
  "video": { "path": "...", "fps": 30, "width": 1920, ... },
  "frame_count": 1234,
  "annotations": [ {"frame_id": 0, "x": 412.5, ...}, ... ]
}
```

### YOLO (`output/<video>_yolo/frame_000000.txt`)

```
0 0.343750 0.398611 0.010000 0.010000
```

(class_id cx cy w h, 全部归一化)

---

## TrackNet 集成说明

- **模型**: TrackNetV2 (ChgygLin/TrackNetV2-pytorch)
- **输入**: 3 帧堆叠 (前一帧/当前帧/下一帧), 9 通道
- **输出**: 3 通道热力图 (对应 3 帧, 我们只取当前帧)
- **推理尺寸**: 288×512 (resize 后跑, 后处理映射回原图)
- **后处理**: 阈值 0.5 → 找最大轮廓 → 中心点 → 映射回原图坐标系
- **自动设备检测**: CUDA > MPS > CPU

### 什么时候需要重新训练?

如果你的视频场景和预训练差距大 (业余比赛、特殊机位、夜场), 标 1-2 万帧后, 用我们导出的 YOLO 数据集 finetune 即可。脚本框架已留好 (`batch.py` 加 `--train` flag 之类)。

---

## 测试

```bash
# 核心逻辑测试 (不需要 cv2/gradio)
python tests/test_integration.py

# 装好依赖后全流程验证
python tests/smoke_test.py
```

12 个集成测试覆盖:
- 标注持久化 (load/save/roundtrip)
- 文件名安全化
- 导出 (JSON + YOLO)
- 预标注工厂 (mock/auto 模式)
- 模型架构 (参数数量范围)
- torch 检测
- 权重检测
