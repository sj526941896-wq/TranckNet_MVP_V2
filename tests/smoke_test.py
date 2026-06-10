"""
冒烟测试 - 安装好依赖后, 跑这个验证基本流程.

用法: python tests/smoke_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_deps():
    """验证依赖都装了."""
    deps = [
        ("cv2", "opencv-python"),
        ("numpy", "numpy"),
        ("PIL", "Pillow"),
        ("gradio", "gradio"),
    ]
    for mod, pkg in deps:
        try:
            __import__(mod)
            print(f"✅ {pkg}")
        except ImportError:
            print(f"❌ {pkg} (pip install {pkg})")
            return False
    return True


def test_core_imports():
    """核心模块导入."""
    from core.video import extract_frames, get_video_info
    from core.labels import load_annotations, save_annotation
    from core.predict import get_pre_annotator
    from core.export import export_json, export_yolo_point
    print("✅ 核心模块导入 OK")
    return True


def test_app_imports():
    """app.py 导入 (要 gradio)."""
    try:
        import app
        assert hasattr(app, "on_upload")
        assert hasattr(app, "on_click")
        assert hasattr(app, "mark_skip")
        assert hasattr(app, "mark_visible")
        assert hasattr(app, "do_export")
        assert hasattr(app, "build_ui")
        print("✅ app.py 导入 OK")
        return True
    except Exception as e:
        print(f"❌ app.py 导入失败: {e}")
        return False


def test_batch_imports():
    try:
        import batch
        assert hasattr(batch, "process_video")
        assert hasattr(batch, "iter_videos")
        print("✅ batch.py 导入 OK")
        return True
    except Exception as e:
        print(f"❌ batch.py 导入失败: {e}")
        return False


def test_synthetic_video(tmpdir: str = "/tmp/smoke_test"):
    """生成一个假视频, 跑完整流程."""
    import cv2
    import numpy as np
    from core.video import extract_frames, get_video_info
    from core.labels import load_annotations, save_annotation, labels_path_for
    from core.predict import get_pre_annotator

    Path(tmpdir).mkdir(parents=True, exist_ok=True)
    video_path = str(Path(tmpdir) / "synthetic.mp4")

    # 生成 30 帧, 1 fps 的 mp4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, 30.0, (640, 480))
    for i in range(30):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # 画个移动的圆
        x = int(320 + 200 * np.sin(i * 0.2))
        y = int(240 + 150 * np.cos(i * 0.2))
        cv2.circle(frame, (x, y), 20, (0, 255, 0), -1)
        cv2.putText(frame, f"Frame {i}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    # 抽帧
    frame_dir = str(Path(tmpdir) / "frames")
    paths, info = extract_frames(video_path, frame_dir, target_fps=10.0)
    assert len(paths) > 0, "抽帧失败"
    print(f"✅ 抽帧: {len(paths)} 帧 from {info}")

    # 预标注
    annotator = get_pre_annotator(width=640, height=480)
    pred = annotator.predict(paths[0], 0)
    print(f"✅ 预标注: ({pred.x:.1f}, {pred.y:.1f}) vis={pred.visible} conf={pred.confidence:.2f}")

    # 保存
    jsonl = labels_path_for("synthetic.mp4", str(Path(tmpdir) / "labels"))
    save_annotation(jsonl, 0, x=pred.x, y=pred.y, visible=pred.visible,
                    confidence=pred.confidence, modified=False)
    save_annotation(jsonl, 1, x=10, y=20, visible=0, modified=True)

    # 加载
    anns = load_annotations(jsonl)
    assert len(anns) == 2
    print(f"✅ JSONL 加载: {len(anns)} 条")

    # 导出
    from core.export import export_json, export_yolo_point
    json_out = export_json(anns, info.__dict__,
                           str(Path(tmpdir) / "synthetic.json"))
    yolo_out = export_yolo_point(anns, info.__dict__,
                                 str(Path(tmpdir) / "yolo"))
    print(f"✅ JSON 导出: {json_out}")
    print(f"✅ YOLO 导出: {yolo_out}")


if __name__ == "__main__":
    print("=== 依赖检查 ===")
    if not test_deps():
        sys.exit(1)
    print("\n=== 核心模块 ===")
    test_core_imports()
    print("\n=== app.py ===")
    test_app_imports()
    print("\n=== batch.py ===")
    test_batch_imports()
    print("\n=== 端到端流程 (假视频) ===")
    test_synthetic_video()
    print("\n🎉 全部通过 - 你可以跑 python app.py 了!")
