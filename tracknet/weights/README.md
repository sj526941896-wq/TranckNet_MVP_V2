# TrackNet Weights

把 `track.pt` (45MB) 放在这里。

## 一键下载

```bash
python tracknet/download_weights.py
```

## 手动下载

如果自动下载失败:

1. 浏览器打开: <https://github.com/ChgygLin/TrackNetV2-pytorch/raw/main/tf2torch/track.pt>
2. 保存为: `tracknet/weights/track.pt`
3. 验证大小 ≥ 40MB (否则可能下载不完整)

## 验证

```bash
ls -la tracknet/weights/track.pt   # 应 ≥ 40MB
python -c "
from tracknet.preannotator import TrackNetPreAnnotator
ann = TrackNetPreAnnotator('tracknet/weights/track.pt')
print('✅ 权重加载成功')
"
```
