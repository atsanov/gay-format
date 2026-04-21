"""
.gay 映像 エンコード / デコード
"""
import struct
import zlib
import numpy as np
from typing import Optional
from .format import (
    VIDEO_COMPRESS_NONE, VIDEO_COMPRESS_RLE,
    VIDEO_COMPRESS_ZLIB, VIDEO_COMPRESS_DCT,
)


# ===========================
# 色空間変換
# ===========================

def rgb_to_ycbcr(frame: np.ndarray) -> np.ndarray:
    r = frame[:, :, 0].astype(np.float32)
    g = frame[:, :, 1].astype(np.float32)
    b = frame[:, :, 2].astype(np.float32)
    y  =  0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.169 * r - 0.331 * g + 0.500 * b + 128.0
    cr =  0.500 * r - 0.419 * g - 0.081 * b + 128.0
    return np.stack([y, cb, cr], axis=2).clip(0, 255).astype(np.uint8)


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    y  = ycbcr[:, :, 0].astype(np.float32)
    cb = ycbcr[:, :, 1].astype(np.float32) - 128.0
    cr = ycbcr[:, :, 2].astype(np.float32) - 128.0
    r = y + 1.402 * cr
    g = y - 0.344 * cb - 0.714 * cr
    b = y + 1.772 * cb
    return np.stack([r, g, b], axis=2).clip(0, 255).astype(np.uint8)


# ===========================
# クロマサブサンプリング
# ===========================

def chroma_subsample(ycbcr: np.ndarray):
    y  = ycbcr[:, :, 0]
    cb = ycbcr[::2, ::2, 1]
    cr = ycbcr[::2, ::2, 2]
    return y, cb, cr


def chroma_upsample(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    h, w = y.shape
    cb_up = np.repeat(np.repeat(cb, 2, axis=0), 2, axis=1)[:h, :w]
    cr_up = np.repeat(np.repeat(cr, 2, axis=0), 2, axis=1)[:h, :w]
    return np.stack([y, cb_up, cr_up], axis=2)


# ===========================
# DCT 圧縮（8x8ブロック）
# ===========================

def _dct2(block: np.ndarray) -> np.ndarray:
    from scipy.fft import dctn
    return dctn(block.astype(np.float32) - 128.0, norm='ortho')


def _idct2(block: np.ndarray) -> np.ndarray:
    from scipy.fft import idctn
    return idctn(block, norm='ortho') + 128.0


def _encode_channel_dct(channel: np.ndarray, quality: int) -> bytes:
    h, w = channel.shape
    q = max(1, 100 - quality * 10)
    out = []
    for row in range(0, h - h % 8, 8):
        for col in range(0, w - w % 8, 8):
            dct_block = _dct2(channel[row:row+8, col:col+8].astype(np.float32))
            quantized = np.round(dct_block / q).astype(np.int16)
            out.append(quantized.tobytes())
    # 残余（8の倍数でない端）
    remainder_h = h % 8
    remainder_w = w % 8
    meta = struct.pack(">HH", h, w)
    return meta + zlib.compress(b"".join(out), level=6)


def _decode_channel_dct(data: bytes, quality: int) -> np.ndarray:
    h, w = struct.unpack(">HH", data[:4])
    q = max(1, 100 - quality * 10)
    raw = zlib.decompress(data[4:])
    bh = (h // 8)
    bw = (w // 8)
    channel = np.zeros((bh * 8, bw * 8), dtype=np.float32)
    block_bytes = 8 * 8 * 2  # int16
    idx = 0
    for row in range(bh):
        for col in range(bw):
            quantized = np.frombuffer(raw[idx:idx+block_bytes], dtype=np.int16).reshape(8, 8)
            dct_block = quantized.astype(np.float32) * q
            channel[row*8:(row+1)*8, col*8:(col+1)*8] = _idct2(dct_block)
            idx += block_bytes
    return channel[:h, :w].clip(0, 255).astype(np.uint8)


# ===========================
# フレーム圧縮
# ===========================

def encode_frame(
    frame: np.ndarray,
    compress: int,
    level: int,
    prev_frame: Optional[np.ndarray] = None,
    is_keyframe: bool = True,
) -> bytes:
    if compress == VIDEO_COMPRESS_NONE:
        return frame.tobytes()

    elif compress == VIDEO_COMPRESS_RLE:
        flat = frame.flatten()
        out = []
        i = 0
        while i < len(flat):
            val = int(flat[i])
            count = 1
            while i + count < len(flat) and int(flat[i + count]) == val and count < 255:
                count += 1
            out += [count, val]
            i += count
        return bytes(out)

    elif compress == VIDEO_COMPRESS_ZLIB:
        return zlib.compress(frame.tobytes(), level=level)

    elif compress == VIDEO_COMPRESS_DCT:
        if is_keyframe or prev_frame is None:
            # キーフレーム: フル DCT
            flag = b'\x01'
            ycbcr = rgb_to_ycbcr(frame)
            y, cb, cr = chroma_subsample(ycbcr)
            y_data  = _encode_channel_dct(y,  level)
            cb_data = _encode_channel_dct(cb, level)
            cr_data = _encode_channel_dct(cr, level)
            chunks = [flag]
            for d in [y_data, cb_data, cr_data]:
                chunks.append(struct.pack(">I", len(d)) + d)
            return b"".join(chunks)
        else:
            # 差分フレーム
            flag = b'\x00'
            delta = frame.astype(np.int16) - prev_frame.astype(np.int16)
            data = zlib.compress(delta.astype(np.int8).tobytes(), level=level)
            return flag + data

    return frame.tobytes()


def decode_frame(
    data: bytes,
    compress: int,
    level: int,
    width: int,
    height: int,
    channels: int,
    prev_frame: Optional[np.ndarray] = None,
) -> np.ndarray:
    shape = (height, width, channels)

    if compress == VIDEO_COMPRESS_NONE:
        return np.frombuffer(data, dtype=np.uint8).reshape(shape)

    elif compress == VIDEO_COMPRESS_RLE:
        pixels = []
        for i in range(0, len(data), 2):
            count, val = data[i], data[i+1]
            pixels.extend([val] * count)
        return np.array(pixels, dtype=np.uint8).reshape(shape)

    elif compress == VIDEO_COMPRESS_ZLIB:
        raw = zlib.decompress(data)
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape)

    elif compress == VIDEO_COMPRESS_DCT:
        is_keyframe = data[0] == 0x01
        rest = data[1:]
        if is_keyframe:
            channels_data = []
            offset = 0
            for _ in range(3):
                size = struct.unpack(">I", rest[offset:offset+4])[0]
                offset += 4
                ch_data = rest[offset:offset+size]
                offset += size
                channels_data.append(ch_data)
            y  = _decode_channel_dct(channels_data[0], level)
            cb = _decode_channel_dct(channels_data[1], level)
            cr = _decode_channel_dct(channels_data[2], level)
            ycbcr = chroma_upsample(y, cb, cr)
            return ycbcr_to_rgb(ycbcr)
        else:
            raw = zlib.decompress(rest)
            delta = np.frombuffer(raw, dtype=np.int8).reshape(shape)
            if prev_frame is None:
                return delta.astype(np.uint8)
            result = prev_frame.astype(np.int16) + delta.astype(np.int16)
            return result.clip(0, 255).astype(np.uint8)

    return np.zeros(shape, dtype=np.uint8)


# ===========================
# フレーム列シリアライズ
# ===========================

KEYFRAME_INTERVAL = 30  # 30フレームごとにキーフレーム

def encode_frames(frames: list, compress: int, level: int) -> bytes:
    out = []
    prev = None
    for i, frame in enumerate(frames):
        is_key = (i % KEYFRAME_INTERVAL == 0)
        data = encode_frame(frame, compress, level, prev, is_keyframe=is_key)
        out.append(struct.pack(">I", len(data)) + data)
        prev = frame
    return b"".join(out)


def decode_frames(data: bytes, header) -> list:
    frames = []
    prev = None
    offset = 0
    for _ in range(header.frame_count):
        size = struct.unpack(">I", data[offset:offset+4])[0]
        offset += 4
        frame_data = data[offset:offset+size]
        offset += size
        frame = decode_frame(
            frame_data,
            header.video_compress,
            header.video_level,
            header.width,
            header.height,
            header.channels,
            prev,
        )
        frames.append(frame)
        prev = frame
    return frames
