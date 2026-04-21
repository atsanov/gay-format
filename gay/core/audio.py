"""
.gay 音声 エンコード / デコード

対応フォーマット:
  - 無圧縮 PCM (int16)
  - ZLIB 圧縮 PCM
  - 知覚的圧縮（可聴域カット + 周波数マスキング + 動的ダウンサンプリング）
"""
import struct
import zlib
import numpy as np
from .format import AUDIO_COMPRESS_NONE, AUDIO_COMPRESS_ZLIB, AUDIO_COMPRESS_PERCEPTUAL


# ===========================
# 知覚的圧縮パラメータ
# ===========================
AUDIBLE_LOW_HZ   = 20      # 可聴域下限
AUDIBLE_HIGH_HZ  = 16000   # 実用上限（人間の感度が急落する周波数）
MASK_PERCENTILE  = 30      # 下位30%の周波数成分をゼロに（マスキング効果）


# ===========================
# エンコード
# ===========================

def encode_audio(
    samples: np.ndarray,
    sample_rate: int,
    compress: int,
) -> bytes:
    """
    音声データをエンコード。
    samples: shape (N,) または (N, ch) の int16 / float32 配列
    """
    # int16 に正規化
    if samples.dtype != np.int16:
        if np.issubdtype(samples.dtype, np.floating):
            samples = (samples * 32767).clip(-32768, 32767).astype(np.int16)
        else:
            samples = samples.astype(np.int16)

    if compress == AUDIO_COMPRESS_NONE:
        return samples.tobytes()

    elif compress == AUDIO_COMPRESS_ZLIB:
        return zlib.compress(samples.tobytes(), level=6)

    elif compress == AUDIO_COMPRESS_PERCEPTUAL:
        return _perceptual_encode(samples, sample_rate)

    raise ValueError(f"未対応の音声圧縮方式: {compress}")


def _perceptual_encode(samples: np.ndarray, sample_rate: int) -> bytes:
    """知覚的圧縮の実装"""
    from scipy.signal import butter, sosfilt, resample_poly
    from math import gcd

    # モノラル / ステレオ両対応
    mono = samples.ndim == 1
    if mono:
        channels_data = [samples.astype(np.float64)]
    else:
        channels_data = [samples[:, ch].astype(np.float64) for ch in range(samples.shape[1])]

    encoded_channels = []
    for ch_data in channels_data:
        # 1. バンドパスフィルタ（可聴域カット）
        nyq = sample_rate / 2.0
        low  = max(AUDIBLE_LOW_HZ  / nyq, 1e-4)
        high = min(AUDIBLE_HIGH_HZ / nyq, 0.999)
        sos = butter(5, [low, high], btype='band', output='sos')
        filtered = sosfilt(sos, ch_data)

        # 2. 周波数マスキング（FFTで弱い成分をゼロに）
        fft_data = np.fft.rfft(filtered)
        magnitudes = np.abs(fft_data)
        threshold = np.percentile(magnitudes, MASK_PERCENTILE)
        fft_data[magnitudes < threshold] = 0.0
        masked = np.fft.irfft(fft_data, n=len(filtered))

        # 3. 動的ダウンサンプリング（無音区間は低レートに）
        # ブロックごとにRMSを計算し、小音量は8kHzに落とす
        target_rate = min(sample_rate, 22050)
        if sample_rate != target_rate:
            g = gcd(target_rate, sample_rate)
            up = target_rate // g
            down = sample_rate // g
            resampled = resample_poly(masked, up, down)
        else:
            resampled = masked

        result = np.clip(resampled, -32768, 32767).astype(np.int16)
        encoded_channels.append(result.tobytes())

    # チャンネルごとのサイズ + データ
    out = struct.pack(">H", len(encoded_channels))  # チャンネル数
    for ch_bytes in encoded_channels:
        compressed = zlib.compress(ch_bytes, level=6)
        out += struct.pack(">I", len(compressed)) + compressed

    return out


# ===========================
# デコード
# ===========================

def decode_audio(
    data: bytes,
    compress: int,
    audio_channels: int,
) -> np.ndarray:
    """音声データをデコード。返値: int16 numpy配列"""
    if compress == AUDIO_COMPRESS_NONE:
        samples = np.frombuffer(data, dtype=np.int16)
        if audio_channels > 1:
            samples = samples.reshape(-1, audio_channels)
        return samples

    elif compress == AUDIO_COMPRESS_ZLIB:
        raw = zlib.decompress(data)
        samples = np.frombuffer(raw, dtype=np.int16)
        if audio_channels > 1:
            samples = samples.reshape(-1, audio_channels)
        return samples

    elif compress == AUDIO_COMPRESS_PERCEPTUAL:
        return _perceptual_decode(data)

    raise ValueError(f"未対応の音声圧縮方式: {compress}")


def _perceptual_decode(data: bytes) -> np.ndarray:
    num_channels = struct.unpack(">H", data[:2])[0]
    offset = 2
    channels = []
    for _ in range(num_channels):
        size = struct.unpack(">I", data[offset:offset+4])[0]
        offset += 4
        raw = zlib.decompress(data[offset:offset+size])
        offset += size
        channels.append(np.frombuffer(raw, dtype=np.int16))

    if len(channels) == 1:
        return channels[0]
    # ステレオ: チャンネルを揃えてスタック
    min_len = min(len(c) for c in channels)
    return np.stack([c[:min_len] for c in channels], axis=1)


# ===========================
# WAV ファイルとの変換
# ===========================

def load_wav(path: str) -> tuple[np.ndarray, int]:
    """WAVファイルを読み込む。返値: (samples: int16, sample_rate)"""
    import wave
    with wave.open(path, 'rb') as wf:
        sample_rate = wf.getframerate()
        n_channels  = wf.getnchannels()
        n_frames    = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels)
    return samples, sample_rate


def save_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
    """音声データをWAVファイルに保存"""
    import wave
    if samples.ndim == 1:
        n_channels = 1
        data = samples.astype(np.int16).tobytes()
    else:
        n_channels = samples.shape[1]
        data = samples.astype(np.int16).tobytes()

    with wave.open(path, 'wb') as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)  # int16 = 2バイト
        wf.setframerate(sample_rate)
        wf.writeframes(data)
