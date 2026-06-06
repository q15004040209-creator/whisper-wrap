"""
whisper_wrap.py
OpenAI Whisper 轻量级封装 — 音频转文字 & 流式识别
"""

import whisper
import torch
from typing import Optional, Iterator, Dict, Any, List


def load_model(name: str = "base", device: Optional[str] = None) -> whisper.Whisper:
    """
    加载 Whisper 模型

    Args:
        name: 模型名称，选项: tiny / base / small / medium / large / turbo
        device: 运行设备，None 时自动选择 CUDA（若有）或 CPU

    Returns:
        Whisper 模型实例
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(name, device=device)
    return model


class WhisperWrapper:
    """Whisper 封装类，提供简洁的 API 接口"""

    def __init__(self, model_name: str = "base", device: Optional[str] = None):
        self.model = load_model(model_name, device)

    # -------------------------------------------------------------------------
    # 基础转录
    # -------------------------------------------------------------------------

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        temperature: float = 0.0,
        condition_on_previous_text: bool = True,
        word_timestamps: bool = False,
    ) -> Dict[str, Any]:
        """
        将音频文件转录为文字

        Args:
            audio_path: 音频文件路径
            language: 语言代码（None 时自动检测）
            task: "transcribe" 或 "translate"
            initial_prompt: 初始提示词，帮助模型理解上下文
            temperature: 采样温度（0 = 确定型，>0 = 更随机）
            condition_on_previous_text: 是否参考上文字段（提升连贯性）
            word_timestamps: 是否输出词级时间戳

        Returns:
            包含 "text", "segments", "language" 等字段的字典
        """
        options = whisper.DecodingOptions(
            language=language,
            task=task,
            initial_prompt=initial_prompt,
            temperature=temperature,
            condition_on_previous_text=condition_on_previous_text,
            word_timestamps=word_timestamps,
        )
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels).to(self.model.device)
        result = whisper.decode(self.model, mel, options)
        return {
            "text": result.text,
            "segments": [],
            "language": result.language,
        }

    # -------------------------------------------------------------------------
    # 流式识别（基于音频片段批量处理模拟流式）
    # -------------------------------------------------------------------------

    def streaming_recognize(
        self,
        language: Optional[str] = None,
        task: str = "transcribe",
        chunk_size: int = 30,
    ) -> Iterator[Dict[str, Any]]:
        """
        流式语音识别（从麦克风实时输入）

        注意：此方法需要 pyaudio 或 sounddevice库支持录音输入。
        安装方式: pip install sounddevice

        Args:
            language: 语言代码（None 时自动检测）
            task: "transcribe" 或 "translate"
            chunk_size:每次处理的音频时长（秒）

        Yields:
            包含 start, end, text 字段的字典
        """
        try:
            import sounddevice as sd
        except ImportError:
            raise ImportError(
                "流式识别需要 sounddevice 库，请运行: pip install sounddevice"
            )

        samplerate = 16000
        buffer = []
        last_text = ""

        def audio_callback(indata, frames, time, status):
            if status:
                print(status)
            buffer.append(indata.copy())

        stream = sd.InputStream(
            samplerate=samplerate,
            channels=1,
            dtype="float32",
            callback=audio_callback,
        )

        options = whisper.DecodingOptions(
            language=language,
            task=task,
            temperature=0.0,
            condition_on_previous_text=True,
        )

        with stream:
            print(f"🎤 流式识别已启动（语言: {language or '自动检测'}，按 Ctrl+C 停止）")
            import collections
            samples_queue = collections.deque()

            def get_audio_chunks(samplerate, chunk_seconds=chunk_size):
                total_samples = 0
                chunk_samples = samplerate * chunk_seconds
                while True:
                    if len(samples_queue) > 0:
                        yield samples_queue.popleft()
                        total_samples +=1
                    else:
                        import time
                        time.sleep(0.05)

            for chunk in get_audio_chunks(samplerate, chunk_size):
                audio_np = chunk.flatten()
                if len(audio_np) < samplerate * 0.5:
                    continue
                mel = whisper.log_mel_spectrogram(
                    audio_np, n_mels=self.model.dims.n_mels
                ).to(self.model.device)
                result = whisper.decode(self.model, mel, options)
                if result.text and result.text != last_text:
                    last_text = result.text
                    yield {
                        "text": result.text,
                        "language": result.language,
                    }

    # -------------------------------------------------------------------------
    # 语言检测
    # -------------------------------------------------------------------------

    def detect_language(self, audio_path: str) -> Dict[str, Any]:
        """
        检测音频文件的语言

        Args:
            audio_path: 音频文件路径

        Returns:
            包含 detected_language, confidence 等字段的字典
        """
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio, n_mels=self.model.dims.n_mels).to(self.model.device)
        _, probs = self.model.detect_language(mel)
        detected = max(probs, key=probs.get)
        return {
            "detected_language": detected,
            "confidence": probs[detected],
            "all_languages": dict(sorted(probs.items(), key=lambda x: x[1], reverse=True)),
        }


# -----------------------------------------------------------------------------
# 便捷函数（与 openai-whisper 用法对齐）
# -----------------------------------------------------------------------------

def transcribe_audio(
    audio_path: str,
    model_name: str = "base",
    language: Optional[str] = None,
    task: str = "transcribe",
) -> Dict[str, Any]:
    """
    便捷函数：一步完成音频转文字

    Args:
        audio_path: 音频文件路径
        model_name: 模型名称
        language: 语言（None=自动检测）
        task: "transcribe" 或 "translate"

    Returns:
        转录结果字典
    """
    wrapper = WhisperWrapper(model_name)
    return wrapper.transcribe(audio_path, language=language, task=task)