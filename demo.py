#!/usr/bin/env python3
"""
demo.py
whisper-wrap 演示代码：音频转文字 + 流式识别
"""

import sys
import whisper_wrap

# ============================================================================
# Demo 1: 基础音频转文字
# ============================================================================

def demo_transcribe():
    print("=" * 60)
    print("Demo 1: 基础音频转文字")
    print("=" * 60)

    # 加载模型
    model = whisper_wrap.load_model("base")
    print("✅ 模型加载成功 (base)")

    # 转录音频文件（请替换为你的音频文件路径）
    # result = model.transcribe("audio.mp3")
    # print(f"转录结果: {result['text']}")

    # 使用示例（无真实音频文件时）
    print("📝 示例用法:")
    print("   model.transcribe('audio.mp3')")
    print()


# ============================================================================
# Demo 2: 指定语言 +翻译
# ============================================================================

def demo_translate():
    print("=" * 60)
    print("Demo 2: 指定语言转录 & 翻译")
    print("=" * 60)

    wrapper = whisper_wrap.WhisperWrapper("small")
    print("✅ 模型加载成功 (small)")

    # 指定日语转录
    # result = wrapper.transcribe("japanese.wav", language="Japanese")
    # print(f"日语转录: {result['text']}")

    # 翻译为英语
    # result = wrapper.transcribe("japanese.wav", language="Japanese", task="translate")
    # print(f"翻译为英语: {result['text']}")

    print("📝 示例用法:")
    print("   wrapper.transcribe('audio.wav', language='Japanese')")
    print("   wrapper.transcribe('audio.wav', language='Japanese', task='translate')")
    print()


# ============================================================================
# Demo 3: 语言检测
# ============================================================================

def demo_detect_language():
    print("=" * 60)
    print("Demo 3: 语言检测")
    print("=" * 60)

    wrapper = whisper_wrap.WhisperWrapper("base")
    print("✅ 模型加载成功 (base)")

    # 检测语言（请替换为你的音频文件路径）
    # result = wrapper.detect_language("audio.mp3")
    # print(f"检测到的语言: {result['detected_language']}")
    # print(f"置信度: {result['confidence']:.2%}")

    print("📝 示例用法:")
    print("   wrapper.detect_language('audio.mp3')")
    print()


# ============================================================================
# Demo 4: 流式识别（麦克风实时输入）
# ============================================================================

def demo_streaming():
    print("=" * 60)
    print("Demo 4: 流式语音识别（麦克风实时输入）")
    print("=" * 60)

    print("📝 示例用法（需要安装 sounddevice）:")
    print("   pip install sounddevice")
    print()
    print("   wrapper = whisper_wrap.WhisperWrapper('base')")
    print("   for segment in wrapper.streaming_recognize(language='zh'):")
    print("       print(f\"[{segment['start']:.1f}s - {segment['end']:.1f}s] {segment['text']}\")")
    print()


# ============================================================================
# Demo 5: 便捷函数
# ============================================================================

def demo_convenience():
    print("=" * 60)
    print("Demo 5: 便捷函数一步转录")
    print("=" * 60)

    print("📝 示例用法:")
    print("   result = whisper_wrap.transcribe_audio('audio.mp3', model_name='base')")
    print("   print(result['text'])")
    print()


# ============================================================================
# 主入口
# ============================================================================

if __name__ == "__main__":
    demos = {
        "1": ("基础音频转文字", demo_transcribe),
        "2": ("指定语言 & 翻译", demo_translate),
        "3": ("语言检测", demo_detect_language),
        "4": ("流式识别", demo_streaming),
        "5": ("便捷函数", demo_convenience),
    }

    print()
    print("🎤 whisper-wrap 演示程序")
    print()

    if len(sys.argv) > 1 and sys.argv[1] in demos:
        name, func = demos[sys.argv[1]]
        print(f"▶ 运行: {name}")
        func()
    else:
        for k, (name, _) in demos.items():
            print(f"  [{k}] {name}")
        print()
        print("用法: python demo.py <编号>")
        print()

        # 默认运行全部（非流式部分）
        for k, (name, func) in demos.items():
            if k != "4":  # 跳过流式（需真实麦克风）
                func()