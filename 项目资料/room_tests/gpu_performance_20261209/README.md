# Team 7 GPU 性能实测

2026 年 12 月 9 日。NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 591.86，Windows WDDM。两个模型均以 CUDA FP16 运行。Faster-Whisper 1.2.1，CTranslate2 4.8.2。

使用 `项目资料/field_test/references.json` 的四段原始 WAV，总时长 30.13 秒。每段在断句时补 1.2 秒标定静音。断句一次，得到两个模型共用的 4 个片段，总时长 30.73 秒。每个模型独立进程加载，用同一个片段预热，然后完成三轮。每轮 RTF 为成功的 `speech_to_text` 调用总耗时除以这些调用送入的片段总时长。空转写按成功调用计入。两档均无运行异常。

NVML 从模型加载前开始以 100 毫秒为采样间隔，覆盖加载、预热和三轮推理。两档的加载前整卡基线均为 252 MiB。Windows WDDM 下，`nvidia-smi` 对两个已识别的 ASR 进程均报告显存 `[N/A]`，因此采用整卡采样峰值。GPU 索引为 0。

## 复现

在项目根目录运行。需要本机 CUDA 和 cuDNN 运行库，以及项目的本地模型权重。运行库已在搜索路径时可直接执行。如果运行库位于自定义位置，可将其 DLL 目录以分号连接写入当前进程的 `GPU_DLL_BINS` 环境变量。

```powershell
python -X utf8 .\源码\benchmark_gpu_performance.py --project . --output .\项目资料\room_tests\gpu_performance_recheck
```

实测使用了已通过官方 SHA-256 验证的工作区权重缓存。脚本默认查找 `项目资料/models`，也支持用 `--models` 传入相同权重的副本。

| 模型 | model.bin SHA-256 |
|---|---|
| medium.en | `11b220779aea4c6f3ce9d2549c8a95ea869ed84066864b999531ef53e594fe5b` |
| large-v3 | `69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1` |

## 文件

- `summary.json` 包含报告使用的两组指标和环境摘要。
- `audio.json` 包含四段 WAV 的相对路径、样本数、哈希，以及每个断句片段的时长依据与哈希。
- `medium.en.json` 和 `large-v3.json` 包含进程 ID、逐片段纳秒计时、转写文本、异常列表和逐条显存采样。
- `nvidia-smi.txt` 包含测试前的设备与驱动快照。
- [benchmark_gpu_performance.py](../../../源码/benchmark_gpu_performance.py) 是本次测量脚本。
