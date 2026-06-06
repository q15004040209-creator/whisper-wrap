# whisper-wrap

> OpenAI Whisper 语音识别封装库 — 音频转文字 & 流式识别 Python 工具

[![Star History](https://img.shields.io/github/stars/q15004040209-creator/whisper-wrap?style=flat-square)](https://github.com/q15004040209-creator/whisper-wrap/stargazers)
[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg?style=flat-square)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

> English documentation is available [below](#english).

---

## 中文介绍

### 项目简介

**whisper-wrap** 是对 [OpenAI Whisper](https://github.com/openai/whisper) 的轻量级 Python 封装，专注于简化音频转文字（Speech-to-Text）和流式语音识别的使用流程。

Whisper 是 OpenAI 官方开源的通用语音识别模型，基于大规模弱监督训练，在全球拥有 **92,000+ 星标**，支持99+ 种语言的转录、翻译和语言检测。

### 核心功能

-🎤 **音频转文字** — 支持 MP3、WAV、M4A、FLAC 等主流音频格式
- 🌐 **多语言支持** — 99+ 语言自动检测与转录
- 🔄 **语音翻译** — 非英语语音直接翻译为英语
- ⚡ **流式识别** —实时流式音频识别（Streaming ASR）
- 🛠️ **模型灵活切换** — tiny / base / small / medium / large / turbo 多规格模型

### 支持的模型

| 模型 | 参数量 | 英语专精模型 | 多语言模型 | 显存需求 | 相对速度 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| tiny | 39M | `tiny.en` | `tiny` | ~1 GB | ~32x |
| base | 74M | `base.en` | `base` | ~1 GB | ~16x |
| small | 244M | `small.en` | `small` | ~2 GB | ~6x |
| medium | 769M | `medium.en` | `medium` | ~5 GB | ~2x |
| large | 1550M | N/A | `large` | ~10 GB | 1x |
| turbo | 809M | N/A | `turbo` | ~6 GB | ~8x |

### 快速开始

#### 安装依赖

```bash
pip install -U openai-whisper
```

> 注意：Whisper 依赖 `ffmpeg`，请提前安装：
> - Ubuntu/Debian: `sudo apt update && sudo apt install ffmpeg`
> - macOS: `brew install ffmpeg`
> - Windows: `choco install ffmpeg` 或前往 [ffmpeg.org](https://ffmpeg.org/) 下载

#### 基本音频转文字

```python
import whisper_wrap

# 加载模型（首次运行自动下载）
model = whisper_wrap.load_model("base")

# 转录音频文件
result = model.transcribe("audio.mp3")
print(result["text"])
```

#### 流式语音识别

```python
import whisper_wrap

model = whisper_wrap.load_model("base")

# 启动流式识别（从麦克风实时输入）
for segment in model.streaming_recognize(language="zh"):
    print(f"[{segment['start']:.1f}s - {segment['end']:.1f}s] {segment['text']}")
```

#### 语言检测

```python
import whisper_wrap

model = whisper_wrap.load_model("base")
result = model.detect_language("audio.mp3")
print(f"检测到的语言: {result['language']} (置信度: {result['confidence']:.2%})")
```

#### 指定语言转录

```python
import whisper_wrap

model = whisper_wrap.load_model("medium")
result = model.transcribe(
    "japanese.wav",
    language="Japanese",
    task="transcribe"  # 或 "translate"（翻译为英语）
)
print(result["text"])
```

### 项目结构

```
whisper-wrap/
├── README.md          # 本说明文档
├── README_en.md       # English README
├── whisper_wrap.py    # 核心封装模块
├── demo.py # 演示代码（音频转文字 + 流式识别）
├── requirements.txt  # Python 依赖
└── LICENSE # MIT License
```

### 依赖说明

| 依赖包 | 说明 |
|:---|:---|
| `openai-whisper` | OpenAI 官方 Whisper 模型 |
| `torch` | PyTorch 深度学习框架 |
| `ffmpeg` | 音频预处理（系统级依赖） |

### 开源许可

本项目基于 [OpenAI Whisper](https://github.com/openai/whisper) 构建，遵循 MIT License。

---

## English

### Overview

**whisper-wrap** is a lightweight Python wrapper around [OpenAI Whisper](https://github.com/openai/whisper), designed to make audio-to-text transcription and streaming speech recognition effortless.

Whisper is OpenAI's general-purpose speech recognition model trained on a massive dataset of diverse audio. It supports **99+ languages** for transcription, translation, and language identification, with **92,000+ stars** on GitHub.

### Key Features

- 🎤 **Audio Transcription** — MP3, WAV, M4A, FLAC and more
- 🌐 **Multilingual** — Auto-detect and transcribe 99+ languages
- 🔄 **Translation** — Translate non-English speech to English
- ⚡ **Streaming ASR** — Real-time streaming audio recognition
- 🛠️ **Flexible Models** — tiny / base / small / medium / large / turbo

### Quick Start

```bash
pip install -U openai-whisper
```

```python
import whisper_wrap

# Load model (auto-download on first run)
model = whisper_wrap.load_model("base")

# Transcribe audio file
result = model.transcribe("audio.mp3")
print(result["text"])

# Streaming recognition from microphone
for segment in model.streaming_recognize(language="en"):
    print(f"[{segment['start']:.1f}s - {segment['end']:.1f}s] {segment['text']}")
```

### License

MIT License — same as [OpenAI Whisper](https://github.com/openai/whisper).