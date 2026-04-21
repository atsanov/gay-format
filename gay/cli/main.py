"""
.gay CLI ツール
使い方:
  gay encode image input.png output.gay
  gay encode audio input.wav output.gay
  gay encode video input/ output.gay --fps 30
  gay decode output.gay --to png
  gay play output.gay
  gay info output.gay
"""
import argparse
import sys
from pathlib import Path


def cmd_encode(args):
    from gay.encoder import GayEncoder
    from gay.core.format import (
        VIDEO_COMPRESS_NONE, VIDEO_COMPRESS_RLE,
        VIDEO_COMPRESS_ZLIB, VIDEO_COMPRESS_DCT,
        AUDIO_COMPRESS_NONE, AUDIO_COMPRESS_ZLIB, AUDIO_COMPRESS_PERCEPTUAL,
    )

    compress_map = {"none": VIDEO_COMPRESS_NONE, "rle": VIDEO_COMPRESS_RLE,
                    "zlib": VIDEO_COMPRESS_ZLIB, "dct": VIDEO_COMPRESS_DCT}
    acompress_map = {"none": AUDIO_COMPRESS_NONE, "zlib": AUDIO_COMPRESS_ZLIB,
                     "perceptual": AUDIO_COMPRESS_PERCEPTUAL}

    enc = GayEncoder()
    vc = compress_map.get(args.compress, VIDEO_COMPRESS_DCT)
    ac = acompress_map.get(args.audio_compress, AUDIO_COMPRESS_PERCEPTUAL)

    kind = args.kind
    if kind == "image":
        enc.encode_image(args.input, args.output, video_compress=vc, video_level=args.level)
    elif kind == "audio":
        enc.encode_audio(args.input, args.output, audio_compress=ac)
    elif kind == "video":
        import numpy as np
        from PIL import Image
        p = Path(args.input)
        if p.is_dir():
            frame_paths = sorted(p.glob("*.png")) + sorted(p.glob("*.jpg"))
            frames = [np.array(Image.open(fp).convert("RGB")) for fp in frame_paths]
        else:
            print(f"エラー: {args.input} はディレクトリを指定してください（フレーム画像群）")
            sys.exit(1)
        enc.encode_video(frames, args.output, fps=args.fps, video_compress=vc, video_level=args.level)
    else:
        print(f"不明な種類: {kind}")
        sys.exit(1)


def cmd_decode(args):
    from gay.decoder import GayDecoder
    dec = GayDecoder()
    gf = dec.decode(args.input)
    print(gf.info())

    out = args.output
    fmt = args.to
    if fmt in ("png", "jpg", "jpeg"):
        if not gf.frames:
            print("エラー: 映像データがありません")
            sys.exit(1)
        out = out or Path(args.input).with_suffix(f".{fmt}")
        dec.to_image(args.input, str(out))
    elif fmt == "wav":
        out = out or Path(args.input).with_suffix(".wav")
        dec.to_wav(args.input, str(out))
    else:
        print("エラー: --to に png / jpg / wav を指定してください")
        sys.exit(1)


def cmd_play(args):
    from gay.player.player import GayPlayer
    player = GayPlayer()
    player.play(args.input, loop=args.loop)


def cmd_info(args):
    from gay.decoder import GayDecoder
    dec = GayDecoder()
    gf = dec.decode(args.input)
    print(gf.info())

    import os
    size = os.path.getsize(args.input)
    print(f"  ファイルサイズ: {size:,} バイト")


def main():
    parser = argparse.ArgumentParser(
        prog="gay",
        description=".gay フォーマット CLI — エンコード / デコード / 再生",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- encode ---
    enc_p = sub.add_parser("encode", help="ファイルを .gay にエンコード")
    enc_p.add_argument("kind", choices=["image", "audio", "video"], help="エンコードする種類")
    enc_p.add_argument("input",  help="入力ファイル / ディレクトリ")
    enc_p.add_argument("output", help="出力 .gay ファイル")
    enc_p.add_argument("--compress", default="dct",
                       choices=["none","rle","zlib","dct"], help="映像圧縮方式 (default: dct)")
    enc_p.add_argument("--level", type=int, default=5, help="圧縮レベル 1-9 (default: 5)")
    enc_p.add_argument("--fps", type=int, default=30, help="動画FPS (default: 30)")
    enc_p.add_argument("--audio-compress", default="perceptual",
                       choices=["none","zlib","perceptual"], help="音声圧縮方式")
    enc_p.set_defaults(func=cmd_encode)

    # --- decode ---
    dec_p = sub.add_parser("decode", help=".gay をデコードしてエクスポート")
    dec_p.add_argument("input", help="入力 .gay ファイル")
    dec_p.add_argument("--to", required=True, choices=["png","jpg","wav"], help="出力フォーマット")
    dec_p.add_argument("--output", help="出力ファイルパス（省略時は自動）")
    dec_p.set_defaults(func=cmd_decode)

    # --- play ---
    play_p = sub.add_parser("play", help=".gay ファイルを再生")
    play_p.add_argument("input", help="入力 .gay ファイル")
    play_p.add_argument("--loop", action="store_true", help="ループ再生")
    play_p.set_defaults(func=cmd_play)

    # --- info ---
    info_p = sub.add_parser("info", help=".gay ファイルの情報を表示")
    info_p.add_argument("input", help="入力 .gay ファイル")
    info_p.set_defaults(func=cmd_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
