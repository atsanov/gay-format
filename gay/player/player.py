"""
.gay プレイヤー
ターミナル上で .gay ファイルを再生・表示する
（PIL/Pillowによるウィンドウ表示 + sounddeviceによる音声再生）
"""
import time
import threading
import numpy as np
from typing import Optional

from ..decoder import GayDecoder, GayFile
from ..core.format import TYPE_IMAGE, TYPE_VIDEO, TYPE_AUDIO, TYPE_VIDEO_AUDIO


class GayPlayer:
    """
    .gay プレイヤー

    使用例:
        player = GayPlayer()
        player.play("file.gay")          # 自動判別
        player.show_image("image.gay")   # 画像表示
        player.play_audio("audio.gay")   # 音声再生
        player.play_video("video.gay")   # 動画再生
    """

    def __init__(self, decoder: Optional[GayDecoder] = None):
        self.decoder = decoder or GayDecoder()

    # =====================
    # 自動判別再生
    # =====================

    def play(self, path: str, loop: bool = False) -> None:
        """ファイルタイプを自動判別して再生"""
        gf = self.decoder.decode(path)
        print(gf.info())
        print()

        ft = gf.header.file_type
        if ft == TYPE_IMAGE:
            self.show_image_data(gf)
        elif ft == TYPE_VIDEO:
            self.play_video_data(gf, loop=loop)
        elif ft == TYPE_AUDIO:
            self.play_audio_data(gf)
        elif ft == TYPE_VIDEO_AUDIO:
            self.play_video_audio_data(gf, loop=loop)
        else:
            raise ValueError(f"未対応のファイルタイプ: {ft}")

    # =====================
    # 画像表示
    # =====================

    def show_image(self, path: str) -> None:
        gf = self.decoder.decode(path)
        self.show_image_data(gf)

    def show_image_data(self, gf: GayFile) -> None:
        from PIL import Image
        if not gf.frames:
            raise ValueError("映像データがありません")
        img = Image.fromarray(gf.frames[0])
        print(f"🖼  画像表示: {gf.header.width}x{gf.header.height}")
        img.show()

    # =====================
    # 音声再生
    # =====================

    def play_audio(self, path: str) -> None:
        gf = self.decoder.decode(path)
        self.play_audio_data(gf)

    def play_audio_data(self, gf: GayFile) -> None:
        if gf.audio is None:
            raise ValueError("音声データがありません")
        try:
            import sounddevice as sd
        except ImportError:
            print("⚠️  sounddevice が見つかりません: pip install sounddevice")
            return

        audio = gf.audio.astype(np.float32) / 32768.0
        sr = gf.header.audio_sample_rate
        dur = len(audio) / sr
        print(f"🔊 音声再生: {sr}Hz / {gf.header.audio_channels}ch / {dur:.2f}秒")
        sd.play(audio, samplerate=sr)
        sd.wait()
        print("✅ 再生完了")

    # =====================
    # 動画再生（映像のみ）
    # =====================

    def play_video(self, path: str, loop: bool = False) -> None:
        gf = self.decoder.decode(path)
        self.play_video_data(gf, loop=loop)

    def play_video_data(self, gf: GayFile, loop: bool = False) -> None:
        from PIL import Image
        if not gf.frames:
            raise ValueError("映像データがありません")

        fps = max(gf.header.fps, 1)
        spf = 1.0 / fps  # seconds per frame
        print(f"🎬 動画再生: {gf.header.width}x{gf.header.height} @ {fps}fps / {len(gf.frames)}フレーム")

        try:
            self._play_frames_window(gf.frames, spf, loop)
        except Exception as e:
            print(f"⚠️  ウィンドウ表示に失敗: {e}")
            print("   ターミナルモードで代替表示します")
            self._play_frames_terminal(gf.frames, spf, loop)

    def _play_frames_window(self, frames, spf, loop):
        """PIL ウィンドウで再生（ImageTkが必要）"""
        import tkinter as tk
        from PIL import ImageTk, Image

        root = tk.Tk()
        root.title(".gay Player")

        first = Image.fromarray(frames[0])
        tk_img = ImageTk.PhotoImage(first)
        label = tk.Label(root, image=tk_img)
        label.pack()

        idx = [0]
        running = [True]

        def next_frame():
            if not running[0]:
                return
            frame_img = Image.fromarray(frames[idx[0]])
            photo = ImageTk.PhotoImage(frame_img)
            label.config(image=photo)
            label.image = photo
            idx[0] += 1
            if idx[0] >= len(frames):
                if loop:
                    idx[0] = 0
                else:
                    running[0] = False
                    root.after(500, root.destroy)
                    return
            root.after(int(spf * 1000), next_frame)

        root.after(0, next_frame)
        root.protocol("WM_DELETE_WINDOW", lambda: (running.__setitem__(0, False), root.destroy()))
        root.mainloop()

    def _play_frames_terminal(self, frames, spf, loop):
        """ターミナル上でASCII表示（フォールバック）"""
        import sys
        print("  [ターミナル再生モード: Ctrl+C で停止]")
        try:
            while True:
                for i, frame in enumerate(frames):
                    sys.stdout.write(f"\r  フレーム {i+1}/{len(frames)}")
                    sys.stdout.flush()
                    time.sleep(spf)
                if not loop:
                    break
            print("\n✅ 再生完了")
        except KeyboardInterrupt:
            print("\n⏹  停止しました")

    # =====================
    # 動画 + 音声再生
    # =====================

    def play_video_audio(self, path: str, loop: bool = False) -> None:
        gf = self.decoder.decode(path)
        self.play_video_audio_data(gf, loop=loop)

    def play_video_audio_data(self, gf: GayFile, loop: bool = False) -> None:
        if gf.audio is None:
            print("⚠️  音声なし。映像のみ再生します")
            self.play_video_data(gf, loop=loop)
            return

        # 音声を別スレッドで再生
        audio_thread = threading.Thread(
            target=self._audio_thread,
            args=(gf.audio, gf.header.audio_sample_rate),
            daemon=True,
        )
        audio_thread.start()

        # 映像をメインスレッドで再生
        self.play_video_data(gf, loop=loop)
        audio_thread.join(timeout=1.0)

    def _audio_thread(self, audio: np.ndarray, sample_rate: int) -> None:
        try:
            import sounddevice as sd
            data = audio.astype(np.float32) / 32768.0
            sd.play(data, samplerate=sample_rate)
            sd.wait()
        except Exception as e:
            print(f"⚠️  音声再生エラー: {e}")
