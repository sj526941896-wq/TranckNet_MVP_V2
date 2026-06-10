# 5 分钟上手

## 1. 装依赖

```bash
cd tracknet-labeler
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# PyTorch (按机器选)
# M3:       pip install torch torchvision
# 5600:     pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 5080:     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 2. 下载 TrackNet 权重 (45MB, 一次性)

```bash
python tracknet/download_weights.py
# 自动从 GitHub 拉. 失败就手动: 浏览器打开
# https://github.com/ChgygLin/TrackNetV2-pytorch/raw/main/tf2torch/track.pt
# 保存到 tracknet/weights/track.pt
```

## 3. 跑冒烟测试 (验证一切正常)

```bash
python tests/smoke_test.py
```

应该看到 `🎉 全部通过`。

## 4. 启动 UI

```bash
python app.py
# 浏览器打开 http://localhost:7860
```

## 5. 流程

1. 上传网球视频 (mp4)
2. 选抽帧率 (默认 10fps)
3. 点"开始抽帧 + 加载标注"
4. **点"⚡ 批量预标注全部未标注帧"** (用 TrackNet 跑完所有帧)
5. 翻帧检查, 勾"编辑模式" → 在图上点 = 修正位置
6. ⏭️ 标不可见 / 👁️ 恢复可见
7. 导出 JSON 或 YOLO 格式

## 6. 跑批量 (在 5080 上)

```bash
python batch.py /path/to/videos/ --fps 10
# 生成的 labels/*.jsonl 可以拉回本地用 UI 继续人工修
```

---

# 关键文件速查

| 文件 | 作用 |
|---|---|
| `app.py` | Gradio UI 入口 |
| `batch.py` | CLI 批量入口, 适合 5080 跑 |
| `core/predict.py` | 预标注工厂 (有 TrackNet 权重就用, 否则 mock) |
| `core/video.py` | 抽帧 |
| `core/labels.py` | JSONL 持久化 |
| `core/export.py` | JSON / YOLO 导出 |
| `tracknet/model.py` | PyTorch TrackNetV2 模型结构 |
| `tracknet/preannotator.py` | 预处理 + 推理 + 后处理 |
| `tracknet/download_weights.py` | 拉权重脚本 |
| `tests/smoke_test.py` | 装好依赖后验证 |
| `tests/test_integration.py` | 12 个核心测试 |

---

# 当前能用 / 还不能

| 功能 | 状态 |
|---|---|
| 视频抽帧 | ✅ |
| TrackNetV2 真实推理 (auto 选后端) | ✅ |
| 翻帧 / 跳转 | ✅ |
| 点击修位置 | ✅ |
| 标记不可见 / 恢复 | ✅ |
| 批量预标注 (一键跑完所有未标注帧) | ✅ |
| JSONL 持久化 | ✅ |
| 导出 JSON / YOLO | ✅ |
| 批量 CLI | ✅ |
| 训练闭环 | ⏳ 标够数据再说 |
| 轨迹回放 / 视频预览 | ⏳ 暂未做 |
