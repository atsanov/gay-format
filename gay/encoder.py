"""
.gay エンコーダー
画像・動画・音声・動画+音声 を .gay フォーマットに変換する
"""
import struct
from pathlib import Path
from typing import Optional, Union
import numpy as np

from .core.format import (
    GayHeader, HEADER_SIZE,
    TYPE_IMAGE, TYPE_VIDEO, TYPE_AUDIO, TYPE_VIDEO_AUDIO,
    VIDEO_COMPRESS_DCT, VIDEO_COMPRESS_ZLIB,
    AUDIO_COMPRESS_PERCEPTUAL, AUDIO_COMPRESS_ZLIB,
)
from .core.video import encode_frames
from .core.audio import encode_audio, load_wav


class GayEncoder:
    """
    .gay フォーマット エンコーダー

    使用例:
        enc = GayEncoder()
        enc.encode_image("input.png", "output.gay")
        enc.encode_audio("input.wav", "output.gay")
        enc.encode_video(frames, "output.gay", fps=30)
        enc.encode_video_audio(frames, audio, 44100, 1, "output.gay", fps=30)
    """

    # =====================
    # 画像
    # =====================
    def encode_image(
        self,
        source: Union[str, np.ndarray],
        output_path: str,
        video_compress: int = VIDEO_COMPRESS_DCT,
        video_level:    int = 5,
    ) -> None:
        """
        画像を .gay にエンコード。
        source: ファイルパス(str) または numpy配列 (H, W, 3/4)
        """
        frame = self._load_image(source)
        h, w, ch = frame.shape

        header = GayHeader(
            file_type=TYPE_IMAGE,
            width=w, height=h, channels=ch,
            fps=0, frame_count=1,
            video_compress=video_compress, video_level=video_level,
            audio_compress=0, audio_sample_rate=0, audio_channels=0,
        )
        frames_data = encode_frames([frame], video_compress, video_level)
        self._write(output_path, header, frames_data=frames_data)
        self._report("画像", source if isinstance(source, str) else None, output_path)

    # =====================
    # 音声のみ
    # =====================
    def encode_audio(
        self,
        source: Union[str, np.ndarray],
        output_path: str,
        sample_rate: Optional[int] = None,
        audio_channels: Optional[int] = None,
        audio_compress: int = AUDIO_COMPRESS_PERCEPTUAL,
    ) -> None:
        """
        音声を .gay にエンコード。
        source: WAVファイルパス または numpy配列 (N,) / (N, ch)
        """
        samples, sr, nch = self._load_audio(source, sample_rate, audio_channels)

        header = GayHeader(
            file_type=TYPE_AUDIO,
            width=0, height=0, channels=0,
            fps=0, frame_count=0,
            video_compress=0, video_level=0,
            audio_compress=audio_compress,
            audio_sample_rate=sr,
            audio_channels=nch,
        )
        audio_data = encode_audio(samples, sr, audio_compress)
        self._write(output_path, header, audio_data=audio_data)
        self._report("音声", source if isinstance(source, str) else None, output_path)

    # =====================
    # 動画のみ
    # =====================
    def encode_video(
        self,
        frames: list,
        output_path: str,
        fps: int = 30,
        video_compress: int = VIDEO_COMPRESS_DCT,
        video_level:    int = 5,
    ) -> None:
        """
        フレームリストを .gay 動画にエンコード。
        frames: numpy配列のリスト (H, W, 3)
        """
        h, w, ch = frames[0].shape
        header = GayHeader(
            file_type=TYPE_VIDEO,
            width=w, height=h, channels=ch,
            fps=fps, frame_count=len(frames),
            video_compress=video_compress, video_level=video_level,
            audio_compress=0, audio_sample_rate=0, audio_channels=0,
        )
        frames_data = encode_frames(frames, video_compress, video_level)
        self._write(output_path, header, frames_data=frames_data)
        self._report("動画", None, output_path, extra=f"{len(frames)}フレーム @ {fps}fps")

    # =====================
    # 動画 + 音声
    # =====================
    def encode_video_audio(
        self,
        frames: list,
        audio_samples: np.ndarray,
        audio_sample_rate: int,
        audio_channels_count: int,
        output_path: str,
        fps: int = 30,
        video_compress: int = VIDEO_COMPRESS_DCT,
        video_level:    int = 5,
        audio_compress: int = AUDIO_COMPRESS_PERCEPTUAL,
    ) -> None:
        """
        動画 + 音声を .gay にエンコード。
        """
        h, w, ch = frames[0].shape
        header = GayHeader(
            file_type=TYPE_VIDEO_AUDIO,
            width=w, height=h, channels=ch,
            fps=fps, frame_count=len(frames),
            video_compress=video_compress, video_level=video_level,
            audio_compress=audio_compress,
            audio_sample_rate=audio_sample_rate,
            audio_channels=audio_channels_count,
        )
        frames_data = encode_frames(frames, video_compress, video_level)
        audio_data  = encode_audio(audio_samples, audio_sample_rate, audio_compress)
        self._write(output_path, header, frames_data=frames_data, audio_data=audio_data)
        self._report(
            "動画+音声", None, output_path,
            extra=f"{len(frames)}フレーム @ {fps}fps / {audio_sample_rate}Hz"
        )

    # =====================
    # 内部ユーティリティ
    # =====================

    def _load_image(self, source) -> np.ndarray:
        if isinstance(source, np.ndarray):
            return source
        from PIL import Image
        return np.array(Image.open(source).convert("RGB"))

    def _load_audio(self, source, sample_rate, audio_channels):
        if isinstance(source, str):
            samples, sr = load_wav(source)
            nch = 1 if samples.ndim == 1 else samples.shape[1]
            return samples, sr, nch
        # numpy配列
        samples = source
        sr  = sample_rate or 44100
        nch = audio_channels or (1 if samples.ndim == 1 else samples.shape[1])
        return samples, sr, nch

    def _write(
        self,
        output_path: str,
        header: GayHeader,
        frames_data: Optional[bytes] = None,
        audio_data:  Optional[bytes] = None,
    ) -> None:
        with open(output_path, "wb") as f:
            f.write(header.to_bytes())
            if frames_data is not None:
                f.write(struct.pack(">I", len(frames_data)))
                f.write(frames_data)
            if audio_data is not None:
                f.write(struct.pack(">I", len(audio_data)))
                f.write(audio_data)

    def _report(self, kind, src_path, out_path, extra=None):
        out_size = Path(out_path).stat().st_size
        print(f"✅ {kind}エンコード完了: {out_path}")
        if src_path:
            src_size = Path(src_path).stat().st_size
            ratio = out_size / src_size * 100
            print(f"   元サイズ  : {src_size:,} B  →  .gay: {out_size:,} B ({ratio:.1f}%)")
        else:
            print(f"   .gay サイズ: {out_size:,} B")
        if extra:
            print(f"   {extra}")
