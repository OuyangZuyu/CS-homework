# 课堂同传源码与检验

初次使用在项目根目录运行 `python -m pip install -r requirements.txt`，然后进入 `源码/` 执行以下命令。
阶段一和整合程序使用本地 Faster-Whisper small.en，首次使用可能需要下载模型。

| 用途 | 程序 | 检验 |
|---|---|---|
| 阶段一 · 语音识别 | `python -X utf8 stage1_asr.py --demo` | `python -X utf8 verify_accuracy.py` |
| 阶段二 · 英译中 | `python -X utf8 stage2_translate.py` | `python -X utf8 verify_translation_accuracy.py` |
| 整合 · 音频到终端双语输出 | `python -X utf8 simtrans_lite.py --wav ../项目资料/demo/lecture.wav` | `python -X utf8 verify_integration.py` |
| 浏览器字幕 | `python -X utf8 stage3_web.py` | `python -X utf8 verify_web.py` |

去掉阶段一的 `--demo` 或整合程序的 `--wav` 参数即使用麦克风。真实翻译需配置
`LLM_BASE_URL`（含 `/v1`）、`LLM_API_KEY` 和 `LLM_MODEL`。整合检验在进程内模拟 API 响应，
检查三对英中字幕是否依次出现。要手动跑整合模拟演示，先在另一个终端运行
`python -X utf8 mock_server.py`，再给整合命令加 `--mock`。

阶段一输出按词计算的准确率与 WER，现场录音步骤见 [field_test](field_test/README.md)。
阶段二的原文和人工参考译文在 `translation_references.json`，逐句按中文字符编辑相似度评分。
可用 `--predictions predictions.json` 离线评分，JSON 为用例 ID 到中文译文的映射。


## 本地语音模型

`models/` 内有 `tiny.en`、`base.en`、`small.en`、`medium.en` 和 `large-v3`。
前四档为英语专用版，`large-v3` 为多语言版。项目转写时指定英语。
默认使用 `small.en`，启动时通过 `--model` 切换，优先从 `项目资料/models/` 加载。

### 独显验收

CUDA 模式需要 NVIDIA 独显，以及与当前 CTranslate2 版本匹配的 CUDA/cuDNN 运行库。
在最终检验机上，用同一组录音比较两档模型：

```powershell
python -X utf8 verify_accuracy.py --model medium.en --asr-device cuda
python -X utf8 verify_accuracy.py --model large-v3 --asr-device cuda
python -X utf8 verify_integration.py --model large-v3 --asr-device cuda
```

现场录音可加 `--audio-dir field_recordings`。麦克风实时识别可运行：

```powershell
python -X utf8 stage1_asr.py --model large-v3 --asr-device cuda
```

`simtrans_lite.py` 也接受相同参数。CPU 默认用 `int8`，CUDA 默认用
`float16`。显存紧张时可加 `--compute-type int8_float16`，或切到 `medium.en`。
`--device` 用于选择麦克风，`--asr-device` 用于选择推理设备。

## 浏览器字幕（已并入源码）

浏览器字幕界面已经并进本目录，运行时不依赖任何早期目录。

```powershell
python -X utf8 stage3_web.py --demo                        # 假数据，不加载模型，先看界面
python -X utf8 stage3_web.py --wav ../项目资料/demo/lecture.wav --mock --speed 3
python -X utf8 stage3_web.py                               # 麦克风 + 真实翻译
```

浏览器打开 `http://127.0.0.1:8765`，点「开始」。真实翻译需要和 `simtrans_lite.py` 相同的
`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`；`--mock` 需先在另一个终端运行
`python -X utf8 mock_server.py`（默认 8791；也可用 `--base-url` 指向别的 mock）。

`stage3_web.py` 是服务端：麦克风 / `--wav` → `stage1_asr` 断句与识别 → `stage2_translate`
逐字流式翻译 → WebSocket 广播；界面在 `web/index.html`。事件顺序是
`status(loading) → status(running) → final_en → zh_delta… → final_zh`，每个事件都带 `en`，
前端按文本贴回自己的行，译文乱序也不会错位。定稿句子默认落到 `项目资料/transcripts/*.jsonl`
（`--no-log` 关闭），页面上的「生成笔记」可导出本次课堂的 markdown 笔记。

`verify_web.py` 的演示模式约 30 秒，检查握手、事件顺序、历史回放、双客户端广播和笔记接口；
加 `--live` 会真的加载 `small.en`，用 `项目资料/demo/lecture.wav` 走完识别→翻译→广播（约 40 秒）。
