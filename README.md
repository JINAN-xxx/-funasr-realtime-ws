# 会议实时转写系统

本项目使用 FunASR 做本地会议转写。FastAPI 同时托管前端页面和 WebSocket 接口，启动后打开浏览器即可使用，不需要单独启动前端或配置代理。

当前产品化方向是单音频流会议实时转写：浏览器持续发送 16 kHz mono PCM，服务端按 VAD-lite 静音切分音频，FunASR 输出稳定字幕片段，并为后续说话人分离和会议纪要保留协议字段。

详细设计见 [docs/meeting-realtime-design.md](docs/meeting-realtime-design.md)。

## 项目结构

```text
ARS/
├─ ars/                       # 应用代码
│  ├─ server.py               # FastAPI 服务和 WebSocket 识别逻辑
│  ├─ compat.py               # Windows / FunASR / CUDA 兼容处理
│  ├─ meeting_summary.py      # 停止录音后的会议纪要生成
│  ├─ text_corrector.py       # 文本后处理
│  └─ static/index.html       # 会议字幕前端页面
├─ docs/
│  └─ meeting-realtime-design.md
├─ scripts/                   # 维护脚本
│  ├─ download_model.py       # 下载模型权重
│  └─ check_funasr_load.py    # 检查模型加载
├─ tests/                     # 手动验证脚本
│  ├─ ws_smoke_test.py        # WebSocket 连通性测试
│  └─ ws_tone_test.py         # 推理链路测试
├─ funasr_ws_server.py        # 兼容启动入口
├─ requirements-realtime.txt  # 依赖
└─ README.md
```

## 快速启动

```powershell
# 创建环境，已有 yolo 环境可跳过
conda create -n yolo python=3.10 -y

# 安装依赖
conda run --no-capture-output -n yolo python -m pip install -r requirements-realtime.txt

# 下载模型权重
conda run --no-capture-output -n yolo python scripts/download_model.py

# 启动会议实时转写服务，带 VAD 和说话人区分
conda run --no-capture-output -n yolo python funasr_ws_server.py --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode silence --max-buffer-seconds 60 --vad-model FunAudioLLM/fsmn-vad --vad-max-segment-ms 6000 --punc-model FunAudioLLM/ct-punc --spk-model FunAudioLLM/cam++ --preset-speakers 2
```

也可以使用包入口启动：

```powershell
conda run --no-capture-output -n yolo python -m ars --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode silence --max-buffer-seconds 60 --vad-model FunAudioLLM/fsmn-vad --vad-max-segment-ms 6000 --punc-model FunAudioLLM/ct-punc --spk-model FunAudioLLM/cam++ --preset-speakers 2
```

如果没有 NVIDIA 显卡，把 `--device cuda:0` 改成 `--device cpu`。

如果更重视整段识别准确率、可以接受停止录音后再出结果，可以把 `--split-mode silence` 改成 `--split-mode session`。

## 使用方式

服务启动后打开：

```text
http://127.0.0.1:8567/
```

页面会自动连接：

```text
ws://127.0.0.1:8567/ws
```

操作流程：点击 `开始`，会议发言会按稳定字幕片段持续显示；点击 `停止` 后会刷新剩余缓冲音频，随后对整段会议音频做一次最终说话人校准。

启用 `--spk-model` 时，实时字幕阶段仍可能先显示临时 `S1`。这是因为实时切片较短，CAM++ 的 speaker 编号会在每次短片段识别中重新开始；停止后整段校准结果会替换临时字幕，并输出更稳定的 `S1` / `S2` 标签。

`--preset-speakers 2` 会告诉 CAM++ 预期有 2 个说话人，适合双人对话测试。真实会议人数不确定时可以去掉这个参数，让模型自动聚类；如果你知道有 3 人或 4 人，可以改成对应数字。`--vad-max-segment-ms 6000` 会让最终说话人校准时按更短片段聚类，避免整段音频被当成一个说话段。

## 会议纪要

会议纪要默认关闭，不会影响实时字幕。想启用云端或内网兼容接口时，先设置 API Key，再启动服务时加上 `--summary-provider openai-compatible`：

```powershell
$env:OPENAI_API_KEY='你的 API Key'
conda run --no-capture-output -n yolo python funasr_ws_server.py --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode silence --max-buffer-seconds 60 --vad-model FunAudioLLM/fsmn-vad --vad-max-segment-ms 6000 --punc-model FunAudioLLM/ct-punc --spk-model FunAudioLLM/cam++ --preset-speakers 2 --summary-provider openai-compatible --summary-model gpt-4.1-mini
```

默认示例使用 `gpt-4.1-mini`，主要是为了降低可用性门槛；如果你的账号有更新模型权限，可以直接把 `--summary-model` 改成目标模型名。

如果使用本地或公司内网的 OpenAI-compatible 服务，改 `--summary-base-url` 和 `--summary-model` 即可：

```powershell
conda run --no-capture-output -n yolo python funasr_ws_server.py --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode silence --max-buffer-seconds 60 --vad-model FunAudioLLM/fsmn-vad --vad-max-segment-ms 6000 --punc-model FunAudioLLM/ct-punc --spk-model FunAudioLLM/cam++ --preset-speakers 2 --summary-provider openai-compatible --summary-base-url http://127.0.0.1:8000/v1 --summary-model your-model
```

也可以先用本地规则占位验证前端流程，不调用 LLM：

```powershell
conda run --no-capture-output -n yolo python funasr_ws_server.py --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode silence --max-buffer-seconds 60 --vad-model FunAudioLLM/fsmn-vad --vad-max-segment-ms 6000 --punc-model FunAudioLLM/ct-punc --spk-model FunAudioLLM/cam++ --preset-speakers 2 --summary-provider local
```

纪要会在点击 `停止` 后生成，顺序是：刷新剩余实时字幕 -> 最终说话人校准 -> 生成会议纪要 -> `done`。前端会展示概览、决议、待办、风险、问题和关键词。

## WebSocket 字幕协议

服务端结果消息兼容旧字段，同时提供会议字幕字段：

```json
{
  "type": "result",
  "protocol": "meeting.v1",
  "seq": 1,
  "speaker": "S1",
  "text": "我们今天讨论Q3预算",
  "start": 1.2,
  "end": 3.5,
  "partial": false,
  "stable": true
}
```

启用 `--spk-model` 后，一条识别结果可能包含多个说话人片段，前端会读取 `segments`：

```json
{
  "type": "result",
  "protocol": "meeting.v1",
  "seq": 2,
  "final_pass": true,
  "replace": true,
  "text": "先说预算我补充风险",
  "segments": [
    {
      "id": "2.1",
      "speaker": "S1",
      "text": "先说预算",
      "start": 10.0,
      "end": 10.8,
      "partial": false,
      "stable": true
    },
    {
      "id": "2.2",
      "speaker": "S2",
      "text": "我补充风险",
      "start": 10.9,
      "end": 12.0,
      "partial": false,
      "stable": true
    }
  ]
}
```

启用会议纪要后，服务端会在停止录音后额外发送一条 `summary` 消息：

```json
{
  "type": "summary",
  "protocol": "meeting.v1",
  "provider": "openai-compatible",
  "model": "gpt-4.1-mini",
  "summary": {
    "summary": "本次会议讨论了Q3预算和交付风险。",
    "decisions": ["下周一前确认最终预算"],
    "action_items": [
      {"owner": "S1", "task": "整理预算调整方案", "due": "下周一"}
    ],
    "risks": ["供应商交付可能延迟"],
    "open_questions": ["是否需要增加备用供应商"],
    "keywords": ["预算", "交付", "风险"]
  }
}
```

## 模型权重

仓库不提交模型权重。其他人拉取代码后，需要执行：

```powershell
conda run --no-capture-output -n yolo python scripts/download_model.py
```

默认会从魔塔 ModelScope 下载：

```text
FunAudioLLM/Fun-ASR-Nano-2512
```

下载后的本地目录为：

```text
FunAudioLLM/Fun-ASR-Nano-2512/
```

说话人区分还需要额外下载：

```powershell
$env:NO_PROXY='*'; $env:no_proxy='*'
conda run --no-capture-output -n yolo python -c "from modelscope.hub.snapshot_download import snapshot_download; snapshot_download('damo/speech_fsmn_vad_zh-cn-16k-common-pytorch', local_dir='FunAudioLLM/fsmn-vad'); snapshot_download('iic/punc_ct-transformer_cn-en-common-vocab471067-large', local_dir='FunAudioLLM/ct-punc'); snapshot_download('iic/speech_campplus_sv_zh-cn_16k-common', local_dir='FunAudioLLM/cam++')"
```

下载后的本地目录为：

```text
FunAudioLLM/fsmn-vad/
FunAudioLLM/ct-punc/
FunAudioLLM/cam++/
```

如需重新下载并覆盖：

```powershell
conda run --no-capture-output -n yolo python scripts/download_model.py --force
```

## 验证

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8567/health -UseBasicParsing
conda run --no-capture-output -n yolo python tests/ws_smoke_test.py --url ws://127.0.0.1:8567/ws --seconds 0.2 --language zh
```

## 说明

- `FunAudioLLM/` 是本地模型权重目录，已在 `.gitignore` 中忽略。
- 日志、录音、缓存和虚拟环境不会提交到仓库。
- 如果 `8567` 端口被占用，可以停止旧进程，或启动时换一个 `--port`。
