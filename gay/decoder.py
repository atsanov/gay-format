"""
.gay デコーダー
.gay ファイルを画像・動画フレーム・音声に展開する
"""
import struct
from pathlib import Path
from typing import Optional
import numpy as np

from .core.format import (
    GayHeader, HEADER_SIZE,
    TYPE_IMAGE, TYPE_VIDEO, TYPE_AUDIO, TYPE_VIDEO_AUDIO,
)
from .core.video import decode_frames
from .core.audio import decode_audio, save_wav


class GayDecoder:
    """
    .gay フォーマット デコーダー

    使用例:
        dec = GayDecoder()
        result = dec.decode("file.gay")
        # result.header, result.frames, result.audio, result.sample_rate
    """

    def decode(self, path: str) -> "GayFile":
        with open(path, "rb") as f:
            raw = f.read()
        return self._parse(raw)

    def decode_bytes(self, data: bytes) -> "GayFile":
        return self._parse(data)

    def _parse(self, raw: bytes) -> "GayFile":
        header = GayHeader.from_bytes(raw[:HEADER_SIZE])
        offset = HEADER_SIZE

        frames = None
        audio  = None

        has_video = header.file_type in (TYPE_IMAGE, TYPE_VIDEO, TYPE_VIDEO_AUDIO)
        has_audio = header.file_type in (TYPE_AUDIO, TYPE_VIDEO_AUDIO)

        if has_video:
            vsize = struct.unpack(">I", raw[offset:offset+4])[0]
            offset += 4
            vdata = raw[offset:offset+vsize]
            offset += vsize
            frames = decode_frames(vdata, header)

        if has_audio:
            asize = struct.unpack(">I", raw[offset:offset+4])[0]
            offset += 4
            adata = raw[offset:offset+asize]
            audio = decode_audio(adata, header.audio_compress, header.audio_channels)

        return GayFile(header=header, frames=frames, audio=audio)

    # =====================
    # エクスポートユーティリティ
    # =====================

    def to_image(self, path: str, output_path: str) -> None:
        """画像 .gay を PNG/JPG に変換"""
        from PIL import Image
        gf = self.decode(path)
        if not gf.frames:
            raise ValueError("映像データがありません")
        img = Image.fromarray(gf.frames[0])
        img.save(output_path)
        print(f"✅ 画像エクスポート: {output_path}")

    def to_wav(self, path: str, output_path: str) -> None:
        """音声 .gay を WAV に変換"""
        gf = self.decode(path)
        if gf.audio is None:
            raise ValueError("音声データがありません")
        save_wav(output_path, gf.audio, gf.header.audio_sample_rate)
        print(f"✅ 音声エクスポート: {output_path}")

    def to_frames(self, path: str) -> list:
        """動画 .gay をフレームリストに展開"""
        gf = self.decode(path)
        return gf.frames or []


class GayFile:
    """デコード結果を保持するコンテナ"""

    def __init__(
        self,
        header: GayHeader,
        frames: Optional[list] = None,
        audio:  Optional[np.ndarray] = None,
    ):
        self.header = header
        self.frames = frames  # list[np.ndarray] or None
        self.audio  = audio   # np.ndarray (int16) or None

    @property
    def sample_rate(self) -> int:
        return self.header.audio_sample_rate

    @property
    def fps(self) -> int:
        return self.header.fps

    def info(self) -> str:
        lines = [".gay ファイル情報:", self.header.summary()]
        if self.frames:
            lines.append(f"  デコード済みフレーム: {len(self.frames)}")
        if self.audio is not None:
            dur = len(self.audio) / max(self.sample_rate, 1)
            lines.append(f"  デコード済み音声: {dur:.2f}秒")
        return "\n".join(lines)
