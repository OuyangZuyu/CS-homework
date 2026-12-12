# 课堂实时英中同传 · Team 7

西湖大学《计算机和程序设计基础A》期末项目 · 期末进度
Team 7：Hanwen Shi、Zuyu Ouyang、Chuan Shan

把英文讲座实时变成「英文 + 中文」双语字幕：麦克风 / WAV → 本地 Faster-Whisper 断句识别 →
学校 LLM 网关流式翻译 → 终端或浏览器 WebSocket 字幕。三段之间的接缝是文本，所以每一段都能
单独验收，出了问题也能定位到具体阶段。

## 进度（2026-11-30）

四件交付物都已生成，统一放在 [期末汇报/Team07_SimTrans](期末汇报/Team07_SimTrans)：

| 交付物 | 状态 | 说明 |
|---|---|---|
| [01_Report / Team07_Report.pdf](期末汇报/Team07_SimTrans/01_Report/Team07_Report.pdf) | 已完成 | 英文 A4 两页，正文 [1]–[8] 引用，文末 8 条 References |
| [02_Source_Code / Team07_Source_Code.zip](期末汇报/Team07_SimTrans/02_Source_Code/Team07_Source_Code.zip) | 已完成 | 14 个文件，只含核心代码与验收，不含模型/数据 |
| [03_AI_Usage / AI_USAGE.md](期末汇报/Team07_SimTrans/03_AI_Usage/AI_USAGE.md) | 已完成 | 核心代码 92% 手写；AI 生成/辅助部分逐模块披露 |
| [04_Presentation / Team07_Presentation.pptx](期末汇报/Team07_SimTrans/04_Presentation/Team07_Presentation.pptx) | 13 页，待补数 | 第 10 页新增「Verifying usability」，第 12 页 References；18 处空白数据位（浅色虚线框/单元格，待补） |

### 剩余待办

- **12 月 13 日前**：补 PPT 里的 18 处空白数据位（浅色虚线框/单元格，可直接点入填写），然后重新导出 PDF 逐页检查。
  - 第 5 页 3 个空白槽：Gateway model、Reference match、Failed / interrupted
  - 第 6 页 1 个空白槽：Gateway output
  - 第 8 页 8 个：GPU 表 6 个单元格 + GPU model / VRAM、Precision 两个槽位
  - 第 9 页 6 个单元格：教室测试表 2 行 × 3 列
- **12 月 14 日前**：确认报告、代码、AI_USAGE 已上传；只传 `01_Report`–`04_Presentation`，
  **不要上传 `models/`**（5 GB，会超 Google Drive 限额，也不在要求的目录结构里）。
- 可选：用真实网关跑一遍 `verify_translation_accuracy.py`，把分数补进报告 4.3 与 PPT 第 5/6 页；
  这一步需要 `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`。

## 目录

```
team project/
├── README.md                    本文件：当前进度与运行入口
├── requirements.txt             Python 依赖
├── 中期汇报/                    期中汇报材料（留档）
├── 源码/                        工作代码、网页和验收脚本
│   ├── stage1_asr.py            音频分段 + Faster-Whisper 识别
│   ├── stage2_translate.py      LLM 流式翻译 + 故障处理
│   ├── stage3_web.py            WebSocket 服务端（终端/浏览器共用）
│   ├── simtrans_lite.py         终端版整合
│   ├── web/index.html           浏览器字幕界面
│   ├── verify_*.py              四个验收脚本
│   └── benchmark_gpu_performance.py
├── 项目资料/                    运行指南、演示音频和验收数据
│   ├── models/                  5 档本地模型
│   ├── room_tests/              教室与 GPU 测试记录
│   └── transcripts/             运行时生成的字幕记录
└── 期末汇报/
    ├── Team07_SimTrans/         提交包（01–04 + models/ 本地副本）
    ├── _build_report/           报告/PPT 的生成脚本与预览（不提交）
    └── 历史版本/                旧稿
```

## 运行

各阶段命令和验收方式见 [运行与检验指南](项目资料/README.md)。

```powershell
python -m pip install -r requirements.txt
cd 源码

# 只看浏览器界面：假数据，不加载模型
python -X utf8 stage3_web.py --demo

# 终端整合：WAV → 识别 → 翻译（需要 LLM 环境变量）
python -X utf8 simtrans_lite.py --wav ../项目资料/demo/lecture.wav

# 浏览器 + 真实流水线：打开 http://127.0.0.1:8765，点「开始」
python -X utf8 stage3_web.py
```

真实翻译需要 `LLM_BASE_URL`（含 `/v1`）、`LLM_API_KEY`、`LLM_MODEL`。没有网关时，先在另一个
终端运行 `python -X utf8 mock_server.py`，再给命令加 `--mock`。

## 换到 GPU 机器

代码不绑定具体机器，识别设备由命令行参数决定。GPU 机器上确认 faster-whisper 能用到 CUDA 后，
用同一组音频和 float16 重跑：

```powershell
cd 源码

# 识别基线（同一组 80 词）
python -X utf8 verify_accuracy.py --asr-device cuda --compute-type float16

# 浏览器实时链路
python -X utf8 stage3_web.py --asr-device cuda --compute-type float16

# 换模型做对比
python -X utf8 verify_accuracy.py --model medium.en --asr-device cuda --compute-type float16
python -X utf8 verify_accuracy.py --model large-v3 --asr-device cuda --compute-type float16
```

`verify_web.py` 固定 small.en + CPU，只验接口、顺序和回放，不用于 GPU 性能对比。

## 验收结果（CPU 基线）

| 命令 | 结果 |
|---|---|
| `verify_accuracy.py` | small.en 词准确率 **96.25%**，WER **3.75%**（80 词 3 处编辑；tiny.en 93.75%，base.en 95.00%） |
| `verify_integration.py` | 3/3 英中句对按序输出（mock 网关） |
| `verify_web.py` | 演示模式 21/21 断言；`--live` 2 对定稿 + 213 条流式增量 |
| `verify_translation_accuracy.py` | 六组提示 × 两份人工参考的评分工具已就绪；真实网关分数尚未采集 |

CPU 基线：Python 3.14.6，Faster-Whisper small.en（int8），无 GPU，识别 RTF 约 0.25×。

## 模型

`项目资料/models/` 与 `期末汇报/Team07_SimTrans/models/` 各有一份 5 档模型（tiny.en、base.en、
small.en、medium.en、large-v3，每份约 5 GB）。默认使用 small.en，代码优先在
`项目资料/models/<name>/` 查找，缺失时自动下载。提交包里有离线用法说明。

## 清理说明

以下重复/旧版内容已移到回收站（需要时可还原），最终实现以 `源码/` 为准。`中期汇报/` 与
`期末汇报/历史版本/` 保留作留档：

- `阶段一_语音识别/`、`阶段二_翻译/`、`阶段三_界面/`（可行性分析阶段的实现，已并入 `源码/`）
- `教程_从零开始/`、`手写上手指南.md`、`优化说明.md`
- 根目录旧版 `simtrans_lite.py`、`mock_server.py`、`verify_optimizations.py`、
  `demo/`、`md2print.py`、`__pycache__/`
