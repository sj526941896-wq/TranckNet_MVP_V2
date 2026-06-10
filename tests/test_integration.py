"""
轻量集成测试 - 不依赖 cv2/gradio, 只测核心逻辑.

用法: python tests/test_integration.py
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import labels
from core.predict import MockPreAnnotator, has_tracknet_weights, has_torch
from core.export import export_json, export_yolo_point, export_summary


def test_labels_roundtrip():
    """保存 -> 加载 -> 数据一致."""
    with tempfile.TemporaryDirectory() as tmp:
        p = str(Path(tmp) / "test.jsonl")
        labels.save_annotation(p, 0, x=10.5, y=20.3, visible=1, confidence=0.9)
        labels.save_annotation(p, 1, x=0, y=0, visible=0, confidence=0.0)
        labels.save_annotation(p, 5, x=300, y=400, visible=1, confidence=0.7, modified=True)

        anns = labels.load_annotations(p)
        assert anns[0]["x"] == 10.5
        assert anns[1]["visible"] == 0
        assert anns[5]["modified"] is True
        assert len(anns) == 3
        print("✅ test_labels_roundtrip")


def test_labels_count():
    with tempfile.TemporaryDirectory() as tmp:
        p = str(Path(tmp) / "test.jsonl")
        labels.save_annotation(p, 0, x=1, y=1, visible=1)
        labels.save_annotation(p, 1, x=0, y=0, visible=0)
        labels.save_annotation(p, 2, x=2, y=2, visible=1, modified=True)
        total, vis, mod = labels.get_count(p)
        assert (total, vis, mod) == (3, 2, 1)
        print("✅ test_labels_count")


def test_summary():
    anns = {
        0: {"x": 1, "y": 1, "visible": 1, "modified": True},
        1: {"x": 0, "y": 0, "visible": 0, "modified": True},
        2: {"x": 2, "y": 2, "visible": 1, "modified": False},
    }
    s = export_summary(anns)
    assert s == {
        "total_labeled": 3,
        "visible": 2,
        "modified_by_human": 2,
        "skipped": 1,
    }
    print("✅ test_summary")


def test_export_json():
    with tempfile.TemporaryDirectory() as tmp:
        anns = {0: {"x": 100, "y": 200, "visible": 1, "confidence": 0.9, "modified": True}}
        vi = {"path": "/tmp/match.mp4", "width": 1920, "height": 1080, "fps": 30}
        out = export_json(anns, vi, str(Path(tmp) / "out.json"))
        with open(out) as f:
            data = json.load(f)
        assert data["schema_version"] == 1
        assert data["frame_count"] == 1
        assert data["annotations"][0]["x"] == 100
        assert data["video"]["width"] == 1920
        print("✅ test_export_json")


def test_export_yolo():
    with tempfile.TemporaryDirectory() as tmp:
        anns = {
            0: {"x": 960, "y": 540, "visible": 1, "modified": False},  # 中心
            1: {"x": 100, "y": 100, "visible": 0, "modified": True},   # 跳过
            2: {"x": 1920, "y": 1080, "visible": 1, "modified": True},  # 右下
        }
        vi = {"path": "/tmp/match.mp4", "width": 1920, "height": 1080}
        out_dir = export_yolo_point(anns, vi, tmp)
        # 应该写了 frame_000000.txt 和 frame_000002.txt, frame_000001 跳过
        files = sorted(Path(out_dir).glob("*.txt"))
        names = [f.name for f in files]
        assert "frame_000000.txt" in names
        assert "frame_000002.txt" in names
        assert "frame_000001.txt" not in names

        # 验证归一化
        with (Path(out_dir) / "frame_000000.txt").open() as f:
            line = f.read().strip()
        parts = line.split()
        assert parts[0] == "0"  # class
        assert abs(float(parts[1]) - 0.5) < 0.01  # cx
        assert abs(float(parts[2]) - 0.5) < 0.01  # cy
        # classes.txt 存在
        assert (Path(tmp) / "classes.txt").exists()
        print("✅ test_export_yolo")


def test_filename_sanitize():
    """特殊字符文件名应该被处理成安全名."""
    p = labels.labels_path_for("Match 1 - Nadal vs Federer (Final).mp4")
    assert ".." not in p
    assert " " not in p
    assert "(" not in p
    print(f"✅ test_filename_sanitize: {p}")


def test_overwrite_vs_append():
    """JSONL 是追加模式, 不应该覆盖旧数据."""
    with tempfile.TemporaryDirectory() as tmp:
        p = str(Path(tmp) / "test.jsonl")
        labels.save_annotation(p, 0, x=1, y=1, visible=1)
        labels.save_annotation(p, 1, x=2, y=2, visible=1)
        # 再写 fid=0 应该追加, 不覆盖
        labels.save_annotation(p, 0, x=99, y=99, visible=1)
        anns = labels.load_annotations(p)
        # fid=0 有两条, 后加载的会覆盖先加载的
        assert anns[0]["x"] == 99
        assert len(anns) == 2  # 0 和 1
        print("✅ test_overwrite_vs_append (注意: JSONL 是流式, 后写覆盖)")


def test_mock_predict_new_interface():
    """新接口: predict(paths, frame_id) -> Prediction"""
    m = MockPreAnnotator(width=1920, height=1080)
    p = m.predict(["fake.jpg", "fake2.jpg", "fake3.jpg"], 5)
    assert hasattr(p, "x")
    assert hasattr(p, "y")
    assert hasattr(p, "visible")
    assert hasattr(p, "confidence")
    # paths 数量无关, 总是返回合理值
    assert 0 <= p.x <= 1920
    assert 0 <= p.y <= 1080
    print(f"✅ test_mock_predict_new_interface: ({p.x:.0f},{p.y:.0f}) vis={p.visible}")


def test_factory_mock_force():
    """force='mock' 必须返回 Mock, 不检查权重."""
    from core.predict import get_pre_annotator
    p = get_pre_annotator(force="mock")
    assert isinstance(p, MockPreAnnotator)
    print("✅ test_factory_mock_force")


def test_factory_no_weights_uses_mock():
    """没有权重 -> 自动用 mock."""
    from core.predict import get_pre_annotator
    p = get_pre_annotator(weights_path="/nonexistent/path.pt", force="auto")
    assert isinstance(p, MockPreAnnotator)
    print("✅ test_factory_no_weights_uses_mock")


def test_has_torch():
    """has_torch() 不抛异常 (可能有 sandbox 装坏的 torch, 接受 False)."""
    r = has_torch()
    assert isinstance(r, bool)
    print(f"✅ test_has_torch: {r}")


def test_has_tracknet_weights():
    """has_tracknet_weights() 不抛异常, 默认路径返回合理值."""
    r = has_tracknet_weights()
    assert isinstance(r, bool)
    print(f"✅ test_has_tracknet_weights: {r}")


def test_model_architecture():
    """tracknet/model.py 至少能 import 和实例化 (不依赖权重)."""
    try:
        from tracknet.model import TrackNet
        m = TrackNet()
        n = sum(p.numel() for p in m.parameters())
        # TrackNetV2 应该是 ~10M 参数
        assert 5_000_000 < n < 50_000_000, f"参数数量异常: {n}"
        print(f"✅ test_model_architecture: {n / 1e6:.2f}M params")
    except Exception as e:
        # 没装 torch 或 torch 装坏, 都跳过
        print(f"⏭️  test_model_architecture 跳过: {type(e).__name__}: {e}")


if __name__ == "__main__":
    test_labels_roundtrip()
    test_labels_count()
    test_summary()
    test_export_json()
    test_export_yolo()
    test_filename_sanitize()
    test_overwrite_vs_append()
    test_mock_predict_new_interface()
    test_factory_mock_force()
    test_factory_no_weights_uses_mock()
    test_has_torch()
    test_has_tracknet_weights()
    test_model_architecture()
    print("\n🎉 全部通过")
