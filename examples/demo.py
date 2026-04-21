"""
.gay フォーマット デモスクリプト
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from pathlib import Path
from gay import GayEncoder, GayDecoder
from gay.core.format import VIDEO_COMPRESS_DCT, AUDIO_COMPRESS_PERCEPTUAL

enc = GayEncoder()
dec = GayDecoder()

W, H = 128, 128

print("=" * 50)
print("  .gay フォーマット デモ")
print("=" * 50)

# 1. 画像
print("\n[1] 画像エンコード / デコード")
r = np.tile(np.linspace(0, 255, W, dtype=np.uint8), (H, 1))
g = np.tile(np.linspace(0, 255, H, dtype=np.uint8)[:, None], (1, W))
b = np.full((H, W), 100, dtype=np.uint8)
img_frame = np.stack([r, g, b], axis=2)

enc.encode_image(img_frame, "/tmp/demo_image.gay")
gf = dec.decode("/tmp/demo_image.gay")
print(gf.info())

# 2. 音声のみ
print("\n[2] 音声エンコード / デコード")
sr = 22050
t = np.linspace(0, 1.0, sr)
audio = (np.sin(2 * np.pi * 440 * t) * 20000).astype(np.int16)
orig_bytes = audio.nbytes

enc.encode_audio(audio, "/tmp/demo_audio.gay", sample_rate=sr,
                 audio_compress=AUDIO_COMPRESS_PERCEPTUAL)
gf = dec.decode("/tmp/demo_audio.gay")
gay_bytes = Path("/tmp/demo_audio.gay").stat().st_size
print(gf.info())
print(f"  圧縮率: {gay_bytes/orig_bytes*100:.1f}% ({orig_bytes:,}B → {gay_bytes:,}B)")

# 3. 動画
print("\n[3] 動画エンコード / デコード")
frames = []
for i in range(60):
    shift = i * 4
    rf = np.tile(np.roll(np.linspace(0, 255, W, dtype=np.uint8), shift), (H, 1))
    gf2 = np.tile(np.linspace(0, 255, H, dtype=np.uint8)[:, None], (1, W))
    bf = np.full((H, W), shift % 256, dtype=np.uint8)
    frames.append(np.stack([rf, gf2, bf], axis=2))

raw_size = sum(f.nbytes for f in frames)
enc.encode_video(frames, "/tmp/demo_video.gay", fps=30,
                 video_compress=VIDEO_COMPRESS_DCT, video_level=5)
gf = dec.decode("/tmp/demo_video.gay")
gay_size = Path("/tmp/demo_video.gay").stat().st_size
print(gf.info())
print(f"  圧縮率: {gay_size/raw_size*100:.2f}% ({raw_size:,}B → {gay_size:,}B)")

# 4. 動画+音声
print("\n[4] 動画+音声エンコード / デコード")
enc.encode_video_audio(
    frames, audio, sr, 1, "/tmp/demo_av.gay",
    fps=30,
    video_compress=VIDEO_COMPRESS_DCT,
    audio_compress=AUDIO_COMPRESS_PERCEPTUAL,
)
gf = dec.decode("/tmp/demo_av.gay")
print(gf.info())
print(f"  .gay サイズ: {Path('/tmp/demo_av.gay').stat().st_size:,}B")

print("\n✅ デモ完了!")
