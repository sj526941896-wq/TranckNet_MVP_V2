"""
下载 TrackNetV2 预训练权重.

来源: ChgygLin/TrackNetV2-pytorch (tf2torch/track.pt), 45MB.

用法:
  python tracknet/download_weights.py
  # 或指定路径:
  python tracknet/download_weights.py --output tracknet/weights/track.pt
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# 让 tracknet/ 可导入
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# 权重 URL
WEIGHTS_URL = "https://github.com/ChgygLin/TrackNetV2-pytorch/raw/main/tf2torch/track.pt"
EXPECTED_SIZE_MB = 43  # 实际 43MB, 留余量


def download(url: str, dst: Path) -> None:
    """流式下载, 显示进度."""
    try:
        import urllib.request
    except ImportError:
        print("urllib 不可用, 请用 pip install requests 后改用 requests")
        sys.exit(1)

    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载: {url}")
    print(f"保存: {dst}")

    # 用 urlretrieve 简单, 进度条自己实现
    response = urllib.request.urlopen(url, timeout=60)
    total = int(response.headers.get("Content-Length", 0))
    chunk = 1024 * 1024  # 1MB
    downloaded = 0
    with dst.open("wb") as f:
        while True:
            data = response.read(chunk)
            if not data:
                break
            f.write(data)
            downloaded += len(data)
            if total > 0:
                pct = downloaded * 100 // total
                bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
                print(f"\r  [{bar}] {pct}% ({downloaded // 1024 // 1024}MB / {total // 1024 // 1024}MB)", end="", flush=True)
    print()  # newline after progress

    size_mb = dst.stat().st_size / 1024 / 1024
    print(f"✅ 下载完成: {size_mb:.1f}MB")
    if size_mb < EXPECTED_SIZE_MB:
        print(f"⚠️  文件偏小 (期望 ~{EXPECTED_SIZE_MB}MB), 可能下载不完整")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output", "-o",
        default=str(ROOT / "tracknet" / "weights" / "track.pt"),
        help="保存路径",
    )
    ap.add_argument("--url", default=WEIGHTS_URL)
    args = ap.parse_args()

    dst = Path(args.output)
    if dst.exists() and dst.stat().st_size > 10 * 1024 * 1024:
        print(f"✅ 已存在 ({dst.stat().st_size / 1024 / 1024:.1f}MB), 跳过")
        print(f"   路径: {dst}")
        print(f"   重新下载请先 rm {dst}")
        return

    print(f"目标: {dst}")
    print(f"源:   {args.url}")
    try:
        download(args.url, dst)
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        print(f"   你可以手动下载: 浏览器打开 {args.url}, 保存到 {dst}")
        sys.exit(1)


if __name__ == "__main__":
    main()
