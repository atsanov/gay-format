from setuptools import setup, find_packages

setup(
    name="gay-format",
    version="0.1.0",
    description="軽量・知覚的圧縮を備えた独自メディアフォーマット .gay のエンコーダー/デコーダー/プレイヤー",
    author="Your Name",
    license="MIT",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "Pillow>=9.0",
        "sounddevice>=0.4",
    ],
    entry_points={
        "console_scripts": [
            "gay=gay.cli.main:main",
        ],
    },
)
