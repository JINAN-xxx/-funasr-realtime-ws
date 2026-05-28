# FunASR WebSocket 语音识别

本项目使用 FunASR 做本地语音识别。FastAPI 同时托管前端页面和 WebSocket 接口，启动后打开浏览器即可使用，不需要单独启动前端或配置代理。

当前采用整段会话识别：点击开始录音，点击停止后，将整段音频一次性送入模型识别。这个方式与 VocoType CLI 的思路一致，准确率通常更稳定。

## 项目结构

```text
ARS/
├─ ars/                       # 应用代码
│  ├─ server.py               # FastAPI 服务和 WebSocket 识别逻辑
│  ├─ compat.py               # Windows / FunASR / CUDA 兼容处理
│  ├─ text_corrector.py       # 文本后处理
│  └─ static/index.html       # 前端页面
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

# 启动服务
conda run --no-capture-output -n yolo python funasr_ws_server.py --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode session --max-buffer-seconds 60
```

也可以使用包入口启动：

```powershell
conda run --no-capture-output -n yolo python -m ars --host 0.0.0.0 --port 8567 --device cuda:0 --language zh --split-mode session --max-buffer-seconds 60
```

如果没有 NVIDIA 显卡，把 `--device cuda:0` 改成 `--device cpu`。

## 使用方式

服务启动后打开：

```text
http://127.0.0.1:8567/
```

页面会自动连接：

```text
ws://127.0.0.1:8567/ws
```

操作流程：点击 `开始`，说话，点击 `停止`，等待识别结果。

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
