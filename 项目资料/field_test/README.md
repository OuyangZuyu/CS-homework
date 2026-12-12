# 阶段一现场准确率测试

本目录含四段 16 kHz 单声道 PCM WAV，以及逐字原文清单 `references.json`。录音来自 [LibriSpeech clean 样例集](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/viewer/clean/validation)，原始语料见 [OpenSLR LibriSpeech](https://www.openslr.org/12)。四段均出自说话人 1272，适合比对同一段语音在不同教室条件下的表现。

## 原始录音基线

在 `源码/` 目录运行：

```powershell
python verify_accuracy.py
```

程序复用 stage1_asr 的断句和转写，逐段打印原文和识别文本。词错误率（WER）为替换、漏词和多词次数之和除以原文词数，词准确率为 1 − WER。总分按原文词数汇总。比对时忽略大小写及大部分标点，保留词内撇号。插入过多时词准确率可能为负。

## 教室测试

1. 用另一台设备在讲台依次播放这四段音频。把待测麦克风放在计划使用的位置。
2. 每段单独录一个文件，开播前保持约两秒房间底噪，播完后留约一秒。保持播放音量、距离和环境与预期课堂一致。
3. 将录音导出为 16 kHz、单声道、PCM 16-bit WAV，以对应的原始文件名存到另一个目录，例如 `field_recordings`。如需转换，可用 `ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le field_recordings/对应原文件名.wav`。
4. 对录回的声音自动转写和计分：

```powershell
python verify_accuracy.py --audio-dir field_recordings
```

可为不同距离或噪声条件各保留一套录音，反复使用同一份原文清单。该流程衡量现场录音经过阶段一断句和转写后的准确率。
