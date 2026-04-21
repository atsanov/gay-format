"""
.gay フォーマット テストスイート
"""
import sys
import os
import numpy as np
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gay.encoder import GayEncoder
from gay.decoder import GayDecoder
from gay.core.format import (
    VIDEO_COMPRESS_NONE, VIDEO_COMPRESS_RLE,
    VIDEO_COMPRESS_ZLIB, VIDEO_COMPRESS_DCT,
    AUDIO_COMPRESS_NONE, AUDIO_COMPRESS_ZLIB, AUDIO_COMPRESS_PERCEPTUAL,
    TYPE_IMAGE, TYPE_VIDEO, TYPE_AUDIO, TYPE_VIDEO_AUDIO,
)

enc = GayEncoder()
dec = GayDecoder()

PASS = "✅"
FAIL = "❌"
results = []


def test(name, fn):
    try:
        fn()
        results.append((PASS, name))
        print(f"{PASS} {name}")
    except Exception as e:
        results.append((FAIL, name))
        print(f"{FAIL} {name}: {e}")


def make_frame(w=64, h=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def make_audio(duration=0.5, sr=22050):
    t = np.linspace(0, duration, int(sr * duration))
    return (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16), sr


# ===========================
# 画像テスト
# ===========================

def _test_image_compress(compress, label):
    frame = make_frame()
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_image(frame, path, video_compress=compress)
        gf = dec.decode(path)
        assert gf.header.file_type == TYPE_IMAGE
        assert gf.frames is not None and len(gf.frames) == 1
        assert gf.frames[0].shape == frame.shape
    finally:
        os.unlink(path)

test("画像エンコード: none", lambda: _test_image_compress(VIDEO_COMPRESS_NONE, "none"))
test("画像エンコード: rle",  lambda: _test_image_compress(VIDEO_COMPRESS_RLE,  "rle"))
test("画像エンコード: zlib", lambda: _test_image_compress(VIDEO_COMPRESS_ZLIB, "zlib"))
test("画像エンコード: dct",  lambda: _test_image_compress(VIDEO_COMPRESS_DCT,  "dct"))


def _test_image_roundtrip():
    """画像の無圧縮は完全一致すること"""
    frame = make_frame(32, 32)
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_image(frame, path, video_compress=VIDEO_COMPRESS_NONE)
        gf = dec.decode(path)
        assert np.array_equal(frame, gf.frames[0]), "ピクセル値が一致しない"
    finally:
        os.unlink(path)

test("画像ラウンドトリップ(無圧縮)", _test_image_roundtrip)


# ===========================
# 音声テスト
# ===========================

def _test_audio_compress(compress, label):
    audio, sr = make_audio()
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_audio(audio, path, sample_rate=sr, audio_compress=compress)
        gf = dec.decode(path)
        assert gf.header.file_type == TYPE_AUDIO
        assert gf.audio is not None
        assert len(gf.audio) > 0
    finally:
        os.unlink(path)

test("音声エンコード: none",       lambda: _test_audio_compress(AUDIO_COMPRESS_NONE, "none"))
test("音声エンコード: zlib",       lambda: _test_audio_compress(AUDIO_COMPRESS_ZLIB, "zlib"))
test("音声エンコード: perceptual", lambda: _test_audio_compress(AUDIO_COMPRESS_PERCEPTUAL, "perceptual"))


def _test_audio_roundtrip():
    audio, sr = make_audio()
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_audio(audio, path, sample_rate=sr, audio_compress=AUDIO_COMPRESS_NONE)
        gf = dec.decode(path)
        assert np.array_equal(audio, gf.audio), "音声データが一致しない"
    finally:
        os.unlink(path)

test("音声ラウンドトリップ(無圧縮)", _test_audio_roundtrip)


# ===========================
# 動画テスト
# ===========================

def _test_video_compress(compress, label):
    frames = [make_frame(seed=i) for i in range(5)]
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_video(frames, path, fps=10, video_compress=compress)
        gf = dec.decode(path)
        assert gf.header.file_type == TYPE_VIDEO
        assert gf.frames is not None
        assert len(gf.frames) == 5
    finally:
        os.unlink(path)

test("動画エンコード: none", lambda: _test_video_compress(VIDEO_COMPRESS_NONE, "none"))
test("動画エンコード: zlib", lambda: _test_video_compress(VIDEO_COMPRESS_ZLIB, "zlib"))
test("動画エンコード: dct",  lambda: _test_video_compress(VIDEO_COMPRESS_DCT,  "dct"))


# ===========================
# 動画+音声テスト
# ===========================

def _test_video_audio():
    frames = [make_frame(seed=i) for i in range(5)]
    audio, sr = make_audio()
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_video_audio(
            frames, audio, sr, 1, path,
            fps=10,
            video_compress=VIDEO_COMPRESS_ZLIB,
            audio_compress=AUDIO_COMPRESS_ZLIB,
        )
        gf = dec.decode(path)
        assert gf.header.file_type == TYPE_VIDEO_AUDIO
        assert gf.frames is not None and len(gf.frames) == 5
        assert gf.audio is not None
    finally:
        os.unlink(path)

test("動画+音声エンコード", _test_video_audio)


# ===========================
# 圧縮率テスト
# ===========================

def _test_compression_ratio():
    frames = [make_frame(64, 64, seed=i) for i in range(30)]
    with tempfile.NamedTemporaryFile(suffix=".gay", delete=False) as f:
        path = f.name
    try:
        enc.encode_video(frames, path, fps=30, video_compress=VIDEO_COMPRESS_DCT, video_level=5)
        import os
        gay_size = os.path.getsize(path)
        raw_size = sum(f.nbytes for f in frames)
        ratio = gay_size / raw_size
        print(f"     圧縮率: {ratio*100:.1f}% ({raw_size:,}B → {gay_size:,}B)")
        assert ratio < 1.0, f"圧縮されていない: {ratio:.2f}"
    finally:
        os.unlink(path)

test("DCT圧縮率 < 100%", _test_compression_ratio)


# ===========================
# 結果サマリー
# ===========================
print()
print("=" * 40)
passed = sum(1 for r in results if r[0] == PASS)
print(f"結果: {passed}/{len(results)} テスト通過")
if passed < len(results):
    print("失敗したテスト:")
    for r in results:
        if r[0] == FAIL:
            print(f"  {r[1]}")
    sys.exit(1)
