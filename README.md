# .gay フォーマット

軽量・知覚的圧縮を備えた独自メディアフォーマット。  
画像・動画・音声（単体 / 組み合わせ）を1つの拡張子 `.gay` で扱えます。

---

## 特徴

- **1拡張子で全対応** — 静止画 / 動画 / 音声のみ / 動画+音声 をすべて `.gay` で統一
- **知覚的圧縮** — 人間に見えない・聞こえない情報を積極的に削除
  - 映像: YCbCr変換 → クロマサブサンプリング → DCT量子化 → DELTA差分
  - 音声: 可聴域カット（20Hz〜16kHz）→ 周波数マスキング → ZLIB
- **シンプルなヘッダー** — わずか24バイト
- **圧縮方式を選べる** — none / rle / zlib / dct（用途に応じて切り替え）

---

## ファイル構造

```
[ヘッダー 24バイト]
  マジックナンバー : "GAYF" (4B)
  バージョン       : 1B  (現在 0x02)
  タイプ           : 1B  (0=画像, 1=動画, 2=音声のみ, 3=動画+音声)
  幅               : 2B
  高さ             : 2B
  チャンネル数     : 1B  (3=RGB, 4=RGBA)
  FPS              : 1B
  フレーム数       : 2B
  映像圧縮方式     : 1B  (0=none, 1=rle, 2=zlib, 3=dct)
  映像圧縮レベル   : 1B
  音声圧縮方式     : 1B  (0=none, 1=zlib, 2=perceptual)
  音声サンプルレート: 2B
  音声チャンネル数 : 1B
  予約領域         : 2B

[映像データブロック]  ← タイプが画像/動画の場合
  データサイズ (4B) + エンコード済みフレーム列

[音声データブロック]  ← タイプが音声/動画+音声の場合
  データサイズ (4B) + エンコード済み音声データ
```

---

## インストール

```bash
git clone https://github.com/yourname/gay-format.git
cd gay-format
pip install -e .
```

**依存ライブラリ:**
```
numpy >= 1.24
scipy >= 1.10
Pillow >= 9.0
sounddevice >= 0.4
```

---

## Python API

### エンコーダー

```python
from gay import GayEncoder
from gay.core.format import VIDEO_COMPRESS_DCT, AUDIO_COMPRESS_PERCEPTUAL

enc = GayEncoder()

# 画像
enc.encode_image("input.png", "output.gay")

# 音声のみ
enc.encode_audio("input.wav", "output.gay")

# 動画（フレームリスト）
enc.encode_video(frames, "output.gay", fps=30)

# 動画 + 音声
enc.encode_video_audio(
    frames, audio_samples, sample_rate=44100, audio_channels_count=1,
    output_path="output.gay", fps=30,
    video_compress=VIDEO_COMPRESS_DCT,
    audio_compress=AUDIO_COMPRESS_PERCEPTUAL,
)
```

### デコーダー

```python
from gay import GayDecoder

dec = GayDecoder()
gf = dec.decode("file.gay")

print(gf.info())          # ファイル情報
frames = gf.frames        # list[np.ndarray] or None
audio  = gf.audio         # np.ndarray (int16) or None
sr     = gf.sample_rate   # int

# エクスポート
dec.to_image("image.gay", "output.png")
dec.to_wav("audio.gay",   "output.wav")
```

### プレイヤー

```python
from gay import GayPlayer

player = GayPlayer()
player.play("file.gay")          # 自動判別
player.show_image("image.gay")   # 画像表示
player.play_audio("audio.gay")   # 音声再生
player.play_video("video.gay")   # 動画再生（映像のみ）
player.play_video_audio("av.gay", loop=True)  # 動画+音声
```

---

## CLI

```bash
# エンコード
gay encode image  input.png   output.gay
gay encode audio  input.wav   output.gay --audio-compress perceptual
gay encode video  frames_dir/ output.gay --fps 30 --compress dct --level 5

# デコード
gay decode file.gay --to png
gay decode file.gay --to wav --output result.wav

# 再生
gay play file.gay
gay play file.gay --loop

# 情報表示
gay info file.gay
```

---

## 映像圧縮方式の比較

| 方式 | 特徴 | 向いている用途 |
|------|------|--------------|
| `none` | 無圧縮・最速 | デバッグ |
| `rle`  | ランレングス | 単色・アニメ的な映像 |
| `zlib` | 汎用圧縮 | バランス重視 |
| `dct`  | DCT+クロマサブサンプリング+DELTA | 実写動画・高圧縮 |

---

## 音声圧縮方式の比較

| 方式 | 特徴 |
|------|------|
| `none` | 無圧縮PCM |
| `zlib` | ZLIB圧縮PCM |
| `perceptual` | 可聴域カット + 周波数マスキング + ZLIB（最小サイズ） |

---

## テスト

```bash
python tests/test_all.py
```

---

## ライセンス

MIT
