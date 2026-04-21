"""
.gay フォーマット 共通定数・ヘッダー定義
"""
import struct
from dataclasses import dataclass
from typing import Optional

# ===========================
# マジックナンバー・バージョン
# ===========================
MAGIC   = b"GAYF"
VERSION = 0x02

HEADER_FORMAT = ">4sBBHHBBHBBBHBH"
HEADER_SIZE   = struct.calcsize(HEADER_FORMAT)  # 24バイト

# ===========================
# ファイルタイプ
# ===========================
TYPE_IMAGE       = 0x00  # 静止画
TYPE_VIDEO       = 0x01  # 動画のみ
TYPE_AUDIO       = 0x02  # 音声のみ
TYPE_VIDEO_AUDIO = 0x03  # 動画+音声

# ===========================
# 映像圧縮方式
# ===========================
VIDEO_COMPRESS_NONE  = 0x00  # 無圧縮
VIDEO_COMPRESS_RLE   = 0x01  # ランレングス
VIDEO_COMPRESS_ZLIB  = 0x02  # ZLIB汎用圧縮
VIDEO_COMPRESS_DCT   = 0x03  # DELTA+DCT+クロマサブサンプリング

VIDEO_COMPRESS_NAMES = {
    VIDEO_COMPRESS_NONE: "none",
    VIDEO_COMPRESS_RLE:  "rle",
    VIDEO_COMPRESS_ZLIB: "zlib",
    VIDEO_COMPRESS_DCT:  "dct",
}

# ===========================
# 音声圧縮方式
# ===========================
AUDIO_COMPRESS_NONE       = 0x00  # 無圧縮
AUDIO_COMPRESS_ZLIB       = 0x01  # ZLIB圧縮
AUDIO_COMPRESS_PERCEPTUAL = 0x02  # 知覚的圧縮（可聴域カット+マスキング）

AUDIO_COMPRESS_NAMES = {
    AUDIO_COMPRESS_NONE:       "none",
    AUDIO_COMPRESS_ZLIB:       "zlib",
    AUDIO_COMPRESS_PERCEPTUAL: "perceptual",
}

# ===========================
# ヘッダーデータクラス
# ===========================
@dataclass
class GayHeader:
    file_type:         int
    width:             int
    height:            int
    channels:          int
    fps:               int
    frame_count:       int
    video_compress:    int
    video_level:       int
    audio_compress:    int
    audio_sample_rate: int
    audio_channels:    int

    def to_bytes(self) -> bytes:
        return struct.pack(
            HEADER_FORMAT,
            MAGIC,
            VERSION,
            self.file_type,
            self.width,
            self.height,
            self.channels,
            self.fps,
            self.frame_count,
            self.video_compress,
            self.video_level,
            self.audio_compress,
            self.audio_sample_rate,
            self.audio_channels,
            0,  # 予約領域
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "GayHeader":
        if len(data) < HEADER_SIZE:
            raise ValueError(f"ヘッダーが短すぎます: {len(data)} < {HEADER_SIZE}")
        fields = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])
        magic, version = fields[0], fields[1]
        if magic != MAGIC:
            raise ValueError(f"マジックナンバーが不正: {magic!r}")
        if version > VERSION:
            raise ValueError(f"未対応バージョン: {version}")
        return cls(
            file_type         = fields[2],
            width             = fields[3],
            height            = fields[4],
            channels          = fields[5],
            fps               = fields[6],
            frame_count       = fields[7],
            video_compress    = fields[8],
            video_level       = fields[9],
            audio_compress    = fields[10],
            audio_sample_rate = fields[11],
            audio_channels    = fields[12],
        )

    def is_image(self) -> bool:
        return self.file_type == TYPE_IMAGE

    def is_video(self) -> bool:
        return self.file_type in (TYPE_VIDEO, TYPE_VIDEO_AUDIO)

    def is_audio_only(self) -> bool:
        return self.file_type == TYPE_AUDIO

    def has_audio(self) -> bool:
        return self.file_type in (TYPE_AUDIO, TYPE_VIDEO_AUDIO)

    def summary(self) -> str:
        lines = [
            f"  タイプ      : {['画像','動画','音声のみ','動画+音声'][self.file_type]}",
        ]
        if not self.is_audio_only():
            lines += [
                f"  解像度      : {self.width}x{self.height} ({self.channels}ch)",
                f"  映像圧縮    : {VIDEO_COMPRESS_NAMES.get(self.video_compress,'?')} (lv{self.video_level})",
            ]
            if self.is_video():
                lines.append(f"  FPS/フレーム: {self.fps}fps / {self.frame_count}フレーム")
        if self.has_audio():
            lines += [
                f"  音声        : {self.audio_sample_rate}Hz / {self.audio_channels}ch",
                f"  音声圧縮    : {AUDIO_COMPRESS_NAMES.get(self.audio_compress,'?')}",
            ]
        return "\n".join(lines)
