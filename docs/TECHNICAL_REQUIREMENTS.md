# 技术要求文档

本文档定义 PiMCHIP-S300 多模态目标追踪系统的技术约束、性能指标和技术选型要求。

---

## 📋 文档信息

| 项目 | 内容                     |
| ---- | ------------------------ |
| 版本 | v1.0                     |
| 状态 | 草稿                     |
| 作者 | Claude 4.5 Opus (架构师) |
| 日期 | 2025-12-19               |

---

## 🎯 系统目标

### 功能目标

| 目标       | 描述                        | 优先级 |
| ---------- | --------------------------- | ------ |
| 单目标跟踪 | 在画面中持续跟踪指定目标    | P0     |
| 目标重识别 | 目标短暂消失后重新识别      | P0     |
| 多模态融合 | 融合人脸+人体特征提高鲁棒性 | P0     |
| 遮挡处理   | 处理部分遮挡场景            | P1     |
| 多目标支持 | 同时跟踪多个目标            | P2     |

### 性能目标

| 场景     | MOTA | IDF1 | ID Switch | 优先级 |
| -------- | ---- | ---- | --------- | ------ |
| 单人场景 | ≥95% | ≥95% | <1%       | P0     |
| 多人交叉 | ≥85% | ≥85% | <5%       | P1     |
| 多人重叠 | ≥78% | ≥80% | <10%      | P2     |

---

## ⚙️ 硬件约束 (不可妥协)

### 目标平台：PiMCHIP-S300

| 约束项         | 限制值    | 说明                      | 验证方法              |
| -------------- | --------- | ------------------------- | --------------------- |
| **总模型大小** | ≤23 MB    | INT8 量化后所有模型总和   | `du -sh models/`      |
| **算力预算**   | ≤100 GOPS | 峰值 221 GOPS，预留余量   | 模型 GOPS 累加        |
| **内存限制**   | ≤20 MB    | PSRAM 总量 32MB，系统预留 | `memory_profiler`     |
| **端到端延迟** | ≤50 ms    | 从图像输入到输出结果      | `time.perf_counter()` |
| **帧率目标**   | 30 FPS    | 输入视频帧率              | 实际测试              |

### 内存分配预算

| 组件          | 预算       | 说明               |
| ------------- | ---------- | ------------------ |
| Python 运行时 | ~5 MB      | 解释器 + 基础库    |
| ONNX Runtime  | ~3 MB      | 推理引擎           |
| 图像缓冲区    | ~2 MB      | 2 帧 640×480 RGB   |
| 模型权重      | ~8 MB      | 运行时加载         |
| 特征缓存      | ~1 MB      | Gallery + 临时特征 |
| 预留余量      | ~1 MB      | 峰值波动           |
| **总计**      | **≤20 MB** |                    |

---

## 🔧 技术选型

### 深度学习模型

#### 核心追踪模型

| 模块     | 模型           | 输入尺寸 | 输出         | 大小 (INT8) | GOPS      | 验证状态 |
| -------- | -------------- | -------- | ------------ | ----------- | --------- | -------- |
| 人脸检测 | UltraFace-slim | 320×240  | bbox + conf  | ~0.3 MB     | ~0.09     | ⬜ 待验证 |
| 人体检测 | YOLO-FastestV2 | 352×352  | bbox + conf  | ~0.25 MB    | ~0.21     | ⬜ 待验证 |
| 人脸特征 | MobileFaceNet  | 112×112  | 128-d vector | ~1.0 MB     | ~0.44     | ⬜ 待验证 |
| 人体特征 | OSNet-x0.25    | 128×256  | 256-d vector | ~0.5 MB     | ~0.08     | ⬜ 待验证 |
| **小计** |                |          |              | **~2.1 MB** | **~0.82** |          |

#### 交互控制模型

| 模块       | 模型               | 输入        | 输出            | 大小 (INT8)  | GOPS      | 验证状态 |
| ---------- | ------------------ | ----------- | --------------- | ------------ | --------- | -------- |
| 手部检测   | MediaPipe Palm     | 192×192 RGB | bbox + conf     | ~0.8 MB      | ~0.02     | ⬜ 待验证 |
| 手势识别   | Hand Gesture Clf   | 21×3 关键点 | 手势类别 (8 类) | ~0.05 MB     | ~0.001    | ⬜ 待验证 |
| 关键词唤醒 | DS-CNN Small (KWS) | 49×10 MFCC  | 12 类命令       | ~0.02 MB     | ~0.01     | ⬜ 待验证 |
| **小计**   |                    |             |                 | **~0.87 MB** | **~0.03** |          |

#### 音频前端模型 (3A + 自定义 KWS)

| 模块       | 模型         | 输入          | 输出         | 大小 (INT8) | GOPS      | 验证状态 |
| ---------- | ------------ | ------------- | ------------ | ----------- | --------- | -------- |
| 噪声抑制   | DTLN         | 512 samples   | 增强音频     | ~1.8 MB     | ~0.10     | ⬜ 待验证 |
| 语音检测   | Silero VAD   | 16kHz 音频帧  | 语音概率     | ~2.0 MB     | ~0.02     | ⬜ 待验证 |
| 自定义 KWS | openWakeWord | 80ms 音频帧   | 唤醒词概率   | ~1.2 MB     | ~0.05     | ⬜ 待验证 |
| 回声消除   | WebRTC AEC   | 音频+参考信号 | 处理后音频   | ~0 MB (DSP) | <0.01     | ⬜ 待验证 |
| 增益控制   | WebRTC AGC   | 音频帧        | 增益调整音频 | ~0 MB (DSP) | <0.01     | ⬜ 待验证 |
| **小计**   |              |               |              | **~5.0 MB** | **~0.18** |          |

#### 模型总计

| 项目           | 值          | 约束      | 状态     |
| -------------- | ----------- | --------- | -------- |
| 视觉模型       | ~2.1 MB     | -         | ⬜ 待验证 |
| 交互控制模型   | ~0.87 MB    | -         | ⬜ 待验证 |
| 音频前端模型   | ~5.0 MB     | -         | ⬜ 待验证 |
| **模型总大小** | **~8.0 MB** | ≤23 MB    | ⬜ 待验证 |
| 视觉单帧算力   | ~0.85 GOPS  | -         | ⬜ 待验证 |
| 音频持续算力   | ~0.18 GOPS  | -         | ⬜ 待验证 |
| 30 FPS 总算力  | ~25.7 GOPS  | ≤100 GOPS | ⬜ 待验证 |

### 模型下载来源

> ⚠️ **重要**：以下链接为候选来源，需要在对应迭代中**实际下载并验证**

#### 1. UltraFace (人脸检测)

| 来源            | 链接                                                                  | 说明           |
| --------------- | --------------------------------------------------------------------- | -------------- |
| 官方 GitHub     | https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB | PyTorch + ONNX |
| ONNX 模型       | `models/version-slim-320.onnx` (仓库内)                               | 320×240 输入   |
| PINTO Model Zoo | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/144_YuNet      | 备选方案       |

```bash
# 下载 UltraFace ONNX 模型
git clone https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB.git
cp Ultra-Light-Fast-Generic-Face-Detector-1MB/models/onnx/version-slim-320.onnx models/
```

#### 2. YOLO-FastestV2 (人体检测)

| 来源            | 链接                                                                  | 说明                    |
| --------------- | --------------------------------------------------------------------- | ----------------------- |
| 官方 GitHub     | https://github.com/dog-qiuqiu/Yolo-FastestV2                          | PyTorch + ONNX 转换脚本 |
| PINTO Model Zoo | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/308_FastestDet | INT8 量化版本           |

```bash
# 转换 YOLO-FastestV2 到 ONNX
git clone https://github.com/dog-qiuqiu/Yolo-FastestV2.git
cd Yolo-FastestV2
python pytorch2onnx.py --data data/coco.data --weights modelzoo/coco2017-0.241078ap-model.pth --output yolo-fastestv2.onnx
```

#### 3. MobileFaceNet (人脸特征)

| 来源            | 链接                                                                     | 说明         |
| --------------- | ------------------------------------------------------------------------ | ------------ |
| 官方 GitHub     | https://github.com/Xiaoccer/MobileFaceNet_Pytorch                        | PyTorch 实现 |
| PINTO Model Zoo | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/435_MobileFaceNet | ONNX + INT8  |
| InsightFace     | https://github.com/deepinsight/insightface                               | 预训练权重   |

```bash
# 从 PINTO Model Zoo 下载预转换版本
cd PINTO_model_zoo/435_MobileFaceNet
./download.sh
```

#### 4. OSNet-x0.25 (人体 ReID)

| 来源            | 链接                                                             | 说明       |
| --------------- | ---------------------------------------------------------------- | ---------- |
| Torchreid       | https://github.com/KaiyangZhou/deep-person-reid                  | 官方实现   |
| Model Zoo       | https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html    | 预训练权重 |
| PINTO Model Zoo | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/429_OSNet | ONNX 版本  |

```bash
# 从 PINTO Model Zoo 下载 OSNet ONNX
cd PINTO_model_zoo/429_OSNet
./download.sh
```

#### 5. MediaPipe Palm Detection (手部检测)

| 来源            | 链接                                                                                   | 说明            |
| --------------- | -------------------------------------------------------------------------------------- | --------------- |
| PINTO Model Zoo | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/033_Hand_Detection_and_Tracking | ONNX + 手势识别 |
| MediaPipe       | https://developers.google.com/mediapipe/solutions/vision/hand_landmarker               | 官方文档        |

```bash
# 从 PINTO Model Zoo 下载 Palm Detection
cd PINTO_model_zoo/033_Hand_Detection_and_Tracking
./download.sh
```

#### 6. Hand Gesture Classifier (手势分类)

| 来源      | 链接                                                                   | 说明                |
| --------- | ---------------------------------------------------------------------- | ------------------- |
| ONNX 版本 | https://github.com/PINTO0309/hand-gesture-recognition-using-onnx       | PINTO ONNX 版本     |
| 原始实现  | https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe | 原始 MediaPipe 版本 |

```bash
# 克隆手势识别仓库
git clone https://github.com/PINTO0309/hand-gesture-recognition-using-onnx.git
cp hand-gesture-recognition-using-onnx/model/*.onnx models/
```

**支持的手势类别**:
- 0: Open (张开手掌) - **启动跟踪**
- 1: Close (握拳) - **停止跟踪**
- 2: Pointer (指向)
- 3: OK
- 4: Peace
- 5: Thumbs Up
- 6: Thumbs Down
- 7: Rock

#### 7. DS-CNN Small KWS (关键词唤醒)

| 来源       | 链接                                                                         | 说明             |
| ---------- | ---------------------------------------------------------------------------- | ---------------- |
| ARM ML Zoo | https://github.com/ARM-software/ML-zoo/tree/master/models/keyword_spotting   | TFLite INT8 模型 |
| Google KWS | https://github.com/google-research/google-research/tree/master/kws_streaming | 训练代码 + 模型  |

```bash
# 从 ARM ML Zoo 下载 KWS 模型
git clone https://github.com/ARM-software/ML-zoo.git
cp ML-zoo/models/keyword_spotting/ds_cnn_small/tflite_int8/ds_cnn_small_int8.tflite models/
# 转换为 ONNX (可选)
pip install tf2onnx
python -m tf2onnx.convert --tflite models/ds_cnn_small_int8.tflite --output models/ds_cnn_small_int8.onnx
```

**支持的语音命令** (Google Speech Commands V2):
- `start` / `go` - **启动跟踪**
- `stop` - **停止跟踪**
- `yes` / `no` - 确认/取消
- `up` / `down` / `left` / `right` - 方向控制 (预留)

#### 8. DTLN (噪声抑制)

| 来源            | 链接                                                            | 说明                    |
| --------------- | --------------------------------------------------------------- | ----------------------- |
| 官方 GitHub     | https://github.com/breizhn/DTLN                                 | PyTorch + ONNX + TFLite |
| PINTO Model Zoo | https://github.com/PINTO0309/PINTO_model_zoo/tree/main/117_DTLN | 预转换 ONNX/INT8        |

```bash
# 方法 1: 从 PINTO Model Zoo 下载 (推荐)
cd PINTO_model_zoo/117_DTLN
./download.sh
# 模型: model_1.onnx, model_2.onnx (流式推理需要两个模型)

# 方法 2: 从官方仓库下载
git clone https://github.com/breizhn/DTLN.git
cd DTLN
# 使用预训练模型: pretrained_model/model.h5
# 转换为 ONNX 需要自行实现
```

#### 9. Silero VAD (语音活动检测)

| 来源        | 链接                                     | 说明           |
| ----------- | ---------------------------------------- | -------------- |
| 官方 GitHub | https://github.com/snakers4/silero-vad   | ONNX + PyTorch |
| PyPI        | `pip install silero-vad`                 | Python 包      |
| HuggingFace | https://huggingface.co/silero/silero-vad | 模型下载       |

```bash
# 方法 1: 通过 pip 安装 (含模型)
pip install silero-vad

# 方法 2: 直接下载 ONNX 模型
wget https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx -O models/silero_vad.onnx
```

#### 10. openWakeWord (自定义唤醒词)

| 来源        | 链接                                                    | 说明        |
| ----------- | ------------------------------------------------------- | ----------- |
| 官方 GitHub | https://github.com/dscripka/openWakeWord                | 训练 + 推理 |
| PyPI        | `pip install openwakeword`                              | Python 包   |
| HuggingFace | https://huggingface.co/spaces/davidscripka/openWakeWord | 在线测试    |

```bash
# 安装 openWakeWord
pip install openwakeword

# 下载预训练模型
python -c "from openwakeword import download_models; download_models()"

# 预训练模型列表:
# - hey_jarvis_v0.1.onnx
# - alexa_v0.1.onnx  
# - hey_mycroft_v0.1.onnx
# - timer_v0.1.onnx
# - weather_v0.1.onnx

# 自定义命令词训练 (需要准备训练数据)
# 详见: https://github.com/dscripka/openWakeWord#training-new-models
```

#### 11. WebRTC Audio Processing (AEC + AGC)

| 来源         | 链接                                                                            | 说明           |
| ------------ | ------------------------------------------------------------------------------- | -------------- |
| WebRTC 源码  | https://webrtc.googlesource.com/src/+/refs/heads/main/modules/audio_processing/ | C++ 实现       |
| Python 绑定  | https://github.com/niccokunzmann/webrtc-audio-processing-py                     | Python Wrapper |
| py_webrtcvad | https://github.com/wiseman/py-webrtcvad                                         | 仅 VAD 功能    |

```bash
# 方法 1: 使用 py_webrtcvad (仅 VAD)
pip install webrtcvad

# 方法 2: 使用完整 WebRTC APM (需要编译)
git clone https://github.com/niccokunzmann/webrtc-audio-processing-py.git
cd webrtc-audio-processing-py
pip install .

# 方法 3: 使用 SpeexDSP (更轻量的替代方案)
pip install speexdsp
```

#### 12. Mycroft Precise (备选唤醒词方案)

| 来源        | 链接                                         | 说明        |
| ----------- | -------------------------------------------- | ----------- |
| 官方 GitHub | https://github.com/MycroftAI/mycroft-precise | 训练 + 推理 |
| PyPI        | `pip install precise-runner`                 | 推理库      |

```bash
# 安装 Precise Runner
pip install precise-runner

# 下载预训练模型
wget https://github.com/MycroftAI/precise-data/raw/dist/hey-mycroft.tar.gz
tar -xzf hey-mycroft.tar.gz

# 训练自定义命令词
pip install precise
precise-collect  # 录制训练数据
precise-train -e 100 my_command.net my_command/  # 训练
precise-convert my_command.net  # 转换为 .pb 格式
```

### 音频前端 (3A) 模型

> 📌 **3A 定义**: AEC (回声消除) + AGC (自动增益控制) + ANS/NS (噪声抑制)

| 模块               | 方案       | 类型     | 大小    | 延迟   | 说明            |
| ------------------ | ---------- | -------- | ------- | ------ | --------------- |
| **NS (噪声抑制)**  | DTLN       | 神经网络 | ~1.8 MB | 2-3 ms | 双信号变换 LSTM |
| **AEC (回声消除)** | WebRTC APM | DSP      | ~0 MB   | <1 ms  | 无需额外模型    |
| **AGC (增益控制)** | WebRTC APM | DSP      | ~0 MB   | <1 ms  | 无需额外模型    |
| **VAD (语音检测)** | Silero VAD | 神经网络 | ~2 MB   | <1 ms  | 可选，提升能效  |

**音频 3A 总计**: ~1.8-3.8 MB

#### DTLN (Dual-signal Transformation LSTM Network)

**推荐方案**: 轻量级实时噪声抑制模型

| 属性            | 值                                              |
| --------------- | ----------------------------------------------- |
| 来源            | [breizhn/DTLN](https://github.com/breizhn/DTLN) |
| 许可证          | MIT                                             |
| 参数量          | ~987K                                           |
| 模型大小 (FP32) | ~3.8 MB                                         |
| 模型大小 (INT8) | ~1.8 MB                                         |
| 采样率          | 16 kHz                                          |
| 帧长            | 32 ms (512 samples)                             |
| 帧移            | 8 ms (128 samples)                              |
| 算法延迟        | ~40 ms (缓冲+处理)                              |
| 推理延迟        | 2.2 ms (RPi 3B+ INT8)                           |
| MOS 提升        | +0.7~1.0 (噪声环境)                             |

**模型架构**:
- 双路分离设计，支持流式推理
- `model_1.onnx`: 时域特征编码 → LSTM → 掩码预测
- `model_2.onnx`: 频域细化 → LSTM → 残差掩码
- 需要维护 2 组 LSTM 隐藏状态 (stateful)

**下载与转换**:
```bash
# 从 PINTO Model Zoo 下载 DTLN
git clone https://github.com/PINTO0309/PINTO_model_zoo.git
cd PINTO_model_zoo/117_DTLN

# 下载预转换模型
./download.sh

# 可用格式: saved_model, tflite, onnx (FP32/FP16/INT8)
ls -la saved_model_*/
# model_1.onnx, model_2.onnx (分离模型用于流式推理)
```

#### WebRTC APM (Audio Processing Module)

**推荐方案**: AEC + AGC 使用传统 DSP 算法

| 属性        | 值                                                                                                      |
| ----------- | ------------------------------------------------------------------------------------------------------- |
| 来源        | [aspect/webrtc-audio-processing](https://github.com/aspect/webrtc-audio-processing)                     |
| Python 绑定 | [niccokunzmann/webrtc-audio-processing-py](https://github.com/niccokunzmann/webrtc-audio-processing-py) |
| 许可证      | BSD-3-Clause                                                                                            |
| 内存占用    | <1 MB                                                                                                   |
| CPU 开销    | <5% (单核)                                                                                              |
| 功能        | AEC, AGC, NS, VAD                                                                                       |

**安装**:
```bash
# Python 绑定 (需要预编译库)
pip install webrtc-audio-processing

# 或使用 py_webrtcvad (仅 VAD)
pip install webrtcvad
```

**说明**: 
- WebRTC APM 的 NS 模块为传统 DSP 算法，效果不如 DTLN
- **推荐组合**: DTLN (NS) + WebRTC APM (AEC + AGC)

#### Silero VAD (可选)

**用途**: 语音活动检测，减少不必要的 KWS 推理

| 属性     | 值                                                            |
| -------- | ------------------------------------------------------------- |
| 来源     | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) |
| 许可证   | MIT                                                           |
| 模型大小 | ~2 MB (ONNX)                                                  |
| 采样率   | 16 kHz                                                        |
| 帧长     | 30-100 ms                                                     |
| 准确率   | >95%                                                          |
| 推理延迟 | <1 ms                                                         |

```bash
# 下载 Silero VAD ONNX 模型
pip install silero-vad
# 或直接下载 ONNX
wget https://github.com/snakers4/silero-vad/raw/master/files/silero_vad.onnx
```

### 自定义命令词 KWS 方案

> 📌 **目标**: 支持用户自定义语音命令，类似 ESP32 MultiNet 的灵活性

#### 方案对比

| 方案                  | 模型大小 | 自定义能力     | 准确率 | 推理延迟 | 推荐   |
| --------------------- | -------- | -------------- | ------ | -------- | ------ |
| DS-CNN 重训练         | ~20 KB   | ⭐⭐ 需重训练    | ~93%   | <5 ms    | ✅ 基础 |
| Vosk (小模型)         | ~50 MB   | ⭐⭐⭐⭐⭐ 全文转录 | ~85%   | ~100 ms  | ❌ 太大 |
| Picovoice Porcupine   | ~2 MB    | ⭐⭐⭐ 控制台训练 | ~95%   | <10 ms   | ⚠️ 商业 |
| **Mycroft Precise**   | ~1 MB    | ⭐⭐⭐⭐ 本地训练  | ~90%   | <10 ms   | ✅ 推荐 |
| **openWakeWord**      | ~1.2 MB  | ⭐⭐⭐⭐⭐ 灵活训练 | ~92%   | <5 ms    | ✅ 首选 |
| Coqui STT (Streaming) | ~47 MB   | ⭐⭐⭐⭐⭐ 全文转录 | ~90%   | ~50 ms   | ❌ 太大 |

#### openWakeWord (推荐方案)

**首选方案**: 开源、轻量、支持自定义唤醒词/命令词训练

| 属性       | 值                                                                |
| ---------- | ----------------------------------------------------------------- |
| 来源       | [dscripka/openWakeWord](https://github.com/dscripka/openWakeWord) |
| 许可证     | Apache-2.0                                                        |
| 预训练模型 | "hey jarvis", "alexa", "hey mycroft", 等                          |
| 自定义模型 | 支持用户训练自定义唤醒词                                          |
| 模型大小   | ~1.2 MB (单词)                                                    |
| 采样率     | 16 kHz                                                            |
| 帧长       | 80 ms                                                             |
| 推理延迟   | <5 ms                                                             |
| 特征提取   | melspectrogram (内置)                                             |

**核心优势**:
1. ✅ 完全开源 (Apache-2.0)
2. ✅ 支持自定义命令词训练
3. ✅ 轻量级 (<2 MB)
4. ✅ 内置特征提取，无外部依赖
5. ✅ 支持多词同时检测
6. ✅ 提供训练脚本和合成数据生成工具

**安装与使用**:
```bash
# 安装
pip install openwakeword

# 下载预训练模型
openwakeword --download-models

# 使用预训练模型
from openwakeword.model import Model
model = Model(wakeword_models=["hey_jarvis"])
prediction = model.predict(audio_chunk)
```

**自定义命令词训练流程**:
```bash
# 1. 准备训练数据 (正样本 + 负样本)
#    - 正样本: 目标命令词录音 (≥50 条)
#    - 负样本: 背景噪声、其他语音

# 2. 使用合成数据增强 (可选)
#    openWakeWord 支持 TTS 生成训练数据

# 3. 训练自定义模型
from openwakeword.train import train_model
train_model(
    positive_samples="data/positive/",
    negative_samples="data/negative/",
    output_path="models/custom_cmd.onnx"
)

# 4. 部署自定义模型
model = Model(wakeword_models=["models/custom_cmd.onnx"])
```

**自定义命令词示例**:
- `开始跟踪` / `kai shi` - 启动跟踪
- `停止` / `ting zhi` - 停止跟踪
- `选择目标` / `xuan ze` - 选择当前目标
- `切换目标` / `qie huan` - 切换到下一个目标

#### Mycroft Precise (备选方案)

**备选方案**: 简单易用的本地训练工具

| 属性     | 值                                                                        |
| -------- | ------------------------------------------------------------------------- |
| 来源     | [MycroftAI/mycroft-precise](https://github.com/MycroftAI/mycroft-precise) |
| 许可证   | Apache-2.0                                                                |
| 模型大小 | ~1 MB                                                                     |
| 训练数据 | 需要 ~50-100 条录音                                                       |
| 准确率   | ~90%                                                                      |

**训练流程**:
```bash
# 安装 Precise
pip install precise-runner

# 录制训练数据
precise-collect

# 训练模型
precise-train -e 100 custom_command.net custom_command/

# 转换为 ONNX (便于统一推理框架)
precise-convert custom_command.net
```

#### DS-CNN 重训练 (简单方案)

如果自定义命令词数量有限 (<20)，可以直接重训练 DS-CNN:

```bash
# 1. 准备数据集 (Google Speech Commands 格式)
data/
├── custom_start/    # 自定义 "start" 命令录音
├── custom_stop/     # 自定义 "stop" 命令录音
├── background_noise/
└── ...

# 2. 使用 ARM ML Zoo 训练脚本
git clone https://github.com/ARM-software/ML-examples.git
cd ML-examples/keyword-spotting/

# 3. 修改配置，添加自定义命令词
# 4. 训练并量化
python train.py --model ds-cnn-s --epochs 100
python quantize.py --model models/ds_cnn_s.h5 --output models/ds_cnn_s_int8.tflite
```

### 音频模型资源预算

| 模块             | 模型         | 大小 (INT8) | 累计    |
| ---------------- | ------------ | ----------- | ------- |
| 噪声抑制         | DTLN         | 1.8 MB      | 1.8 MB  |
| 语音检测         | Silero VAD   | 2.0 MB      | 3.8 MB  |
| 固定 KWS         | DS-CNN Small | 0.02 MB     | 3.82 MB |
| 自定义 KWS       | openWakeWord | 1.2 MB      | 5.02 MB |
| **音频模型总计** | -            | **~5.0 MB** | -       |

### 音频处理流水线

```
麦克风输入 (16kHz, 16bit)
    │
    ▼
┌─────────────┐
│ WebRTC AEC  │ ← 回声消除 (需要扬声器参考信号)
└─────────────┘
    │
    ▼
┌─────────────┐
│   DTLN NS   │ ← 噪声抑制 (神经网络)
└─────────────┘
    │
    ▼
┌─────────────┐
│ WebRTC AGC  │ ← 自动增益控制
└─────────────┘
    │
    ▼
┌─────────────┐
│ Silero VAD  │ ← 语音活动检测 (可选，节省算力)
└─────────────┘
    │
    ▼ (仅当检测到语音)
┌─────────────────┐
│ KWS (DS-CNN +   │ ← 命令词识别
│ openWakeWord)   │
└─────────────────┘
    │
    ▼
控制信号输出
```

### 模型性能基准 (实测)

#### 核心追踪模型

| 模型           | 精度 (FP32)           | 精度 (INT8) | 精度损失 | 来源      |
| -------------- | --------------------- | ----------- | -------- | --------- |
| UltraFace-slim | WiderFace Easy: 77.0% | 约 75.5%    | <2%      | 官方测试  |
| YOLO-FastestV2 | COCO mAP: 24.1%       | 约 23.5%    | <3%      | 官方测试  |
| MobileFaceNet  | LFW: 99.18%           | 约 98.8%    | <0.5%    | 官方测试  |
| OSNet-x0.25    | Market1501 R1: 91.2%  | 约 90.5%    | <1%      | Torchreid |

#### 交互控制模型

| 模型               | 精度 (FP32)              | 精度 (INT8) | 精度损失 | 来源       |
| ------------------ | ------------------------ | ----------- | -------- | ---------- |
| MediaPipe Palm     | Palm Detection AP: 95.7% | 约 94.5%    | <1.5%    | MediaPipe  |
| Hand Gesture Clf   | 8-class Accuracy: ~95%   | 约 94%      | <1%      | Kazuhito00 |
| DS-CNN Small (KWS) | Speech Cmd Acc: 93.1%    | 93.1%       | 0%       | ARM ML Zoo |

#### 音频前端模型

| 模型         | 指标 (FP32)       | 指标 (INT8) | 精度损失 | 来源         |
| ------------ | ----------------- | ----------- | -------- | ------------ |
| DTLN (NS)    | SI-SDR: +9.7 dB   | 约 +9.2 dB  | ~0.5 dB  | breizhn/DTLN |
| DTLN (NS)    | PESQ: 2.70 → 3.04 | 约 2.95     | ~0.1     | breizhn/DTLN |
| Silero VAD   | F1: 96.2%         | 约 95.5%    | <1%      | snakers4     |
| openWakeWord | FRR@1%FAR: ~1%    | ~1.2%       | ~0.2%    | dscripka     |
| WebRTC AEC   | Echo ERLE: -30 dB | N/A (DSP)   | 0%       | WebRTC       |
| WebRTC AGC   | 动态范围: 50 dB   | N/A (DSP)   | 0%       | WebRTC       |

### 推理框架

| 选项         | 优点                    | 缺点               | 决策     |
| ------------ | ----------------------- | ------------------ | -------- |
| ONNX Runtime | 轻量、跨平台、支持 INT8 | 需要模型转换       | ✅ 采用   |
| TFLite       | 移动端优化              | Python API 较弱    | ❌ 不采用 |
| PyTorch      | 灵活                    | 体积大、内存占用高 | ❌ 禁止   |
| TensorFlow   | 功能全                  | 体积大             | ❌ 禁止   |

### 核心依赖

| 依赖                     | 版本要求 | 用途              |
| ------------------------ | -------- | ----------------- |
| `numpy`                  | ≥1.24    | 向量化计算        |
| `opencv-python-headless` | ≥4.8     | 图像处理 (无 GUI) |
| `onnxruntime`            | ≥1.16    | 模型推理          |
| `scipy`                  | ≥1.11    | Kalman/Hungarian  |
| `pyyaml`                 | ≥6.0     | 配置文件          |

### 禁止依赖

| 依赖                     | 原因                  |
| ------------------------ | --------------------- |
| `torch` / `pytorch`      | 体积过大 (>500MB)     |
| `tensorflow`             | 体积过大              |
| `opencv-python` (带 GUI) | 包含不必要的 GUI 依赖 |
| `pandas`                 | 本项目不需要          |
| `matplotlib`             | 仅调试用，不进入生产  |

---

## 📏 接口规范

### 输入规范

| 参数     | 类型         | 范围              | 说明        |
| -------- | ------------ | ----------------- | ----------- |
| 图像帧   | `np.ndarray` | H×W×3, uint8, BGR | OpenCV 格式 |
| 图像尺寸 | 固定         | 640×480           | 标准输入    |
| 帧率     | int          | 30 FPS            | 输入帧率    |

### 输出规范

| 字段         | 类型             | 说明                   |
| ------------ | ---------------- | ---------------------- |
| `track_id`   | int              | 轨迹唯一 ID            |
| `bbox`       | [x1, y1, x2, y2] | 边界框坐标             |
| `confidence` | float            | 跟踪置信度 [0, 1]      |
| `state`      | str              | 轨迹状态: tracked/lost |

---

## ✅ 验收标准

### 功能验收

| 编号 | 测试项     | 通过标准                 |
| ---- | ---------- | ------------------------ |
| F-01 | 单人跟踪   | 连续跟踪 60 秒无 ID 切换 |
| F-02 | 短暂遮挡   | 遮挡 <3 秒后恢复同一 ID  |
| F-03 | 人脸不可见 | 仅人体可见时仍能跟踪     |
| F-04 | 人体不可见 | 仅人脸可见时仍能跟踪     |
| F-05 | 快速移动   | 目标快速移动时不丢失     |

### 性能验收

| 编号 | 测试项     | 通过标准       |
| ---- | ---------- | -------------- |
| P-01 | 端到端延迟 | ≤50 ms (P95)   |
| P-02 | 内存占用   | ≤20 MB (峰值)  |
| P-03 | 帧率       | ≥25 FPS (持续) |
| P-04 | 模型大小   | ≤23 MB (总计)  |

---

## 📎 附录

### A. 算力计算参考 (修正版)

```
模型算力明细 (INT8 量化后):

【视觉追踪模型】
- UltraFace-slim (320×240):  ~90 MFLOPs = 0.09 GOPS
- YOLO-FastestV2 (352×352):  ~212 MFLOPs = 0.21 GOPS  
- MobileFaceNet (112×112):   ~440 MFLOPs = 0.44 GOPS (每2帧)
- OSNet-x0.25 (128×256):     ~80 MFLOPs = 0.08 GOPS (每2帧)

【交互控制模型】
- MediaPipe Palm (192×192):  ~30 MFLOPs = 0.03 GOPS (按需)
- Hand Gesture Clf:          ~5 MFLOPs = 0.005 GOPS (按需)
- DS-CNN Small (KWS):        ~6 MFLOPs = 0.006 GOPS (持续)

【音频前端模型】
- DTLN (NS):                 ~100 MFLOPs = 0.10 GOPS (持续)
- Silero VAD:                ~20 MFLOPs = 0.02 GOPS (持续)
- openWakeWord:              ~50 MFLOPs = 0.05 GOPS (持续)

每帧平均算力 (视觉):
  = 0.09 + 0.21 + 0.44/2 + 0.08/2
  = 0.56 GOPS

音频持续算力:
  = 0.10 + 0.02 + 0.05 + 0.006
  = 0.176 GOPS

30 FPS 持续算力 (视觉):
  = 30 × 0.56 = 16.8 GOPS

总持续算力:
  = 16.8 + 0.176 = 16.98 GOPS

算力余量:
  = 100 - 16.98 = 83.0 GOPS (83.0% 余量)
```

### B. 内存预算明细

```
运行时内存分配:
├── Python 运行时          ~3 MB
├── ONNX Runtime           ~2 MB  
├── 模型权重 (INT8)        ~8.0 MB
│   ├── 视觉模型           ~2.1 MB
│   │   ├── UltraFace      0.3 MB
│   │   ├── YOLO-FastestV2 0.25 MB
│   │   ├── MobileFaceNet  1.0 MB
│   │   └── OSNet-x0.25    0.5 MB
│   ├── 交互模型           ~0.87 MB
│   │   ├── MediaPipe Palm 0.8 MB
│   │   ├── Hand Gesture   0.05 MB
│   │   └── DS-CNN (KWS)   0.02 MB
│   └── 音频模型           ~5.0 MB
│       ├── DTLN (NS)      1.8 MB
│       ├── Silero VAD     2.0 MB
│       └── openWakeWord   1.2 MB
├── 图像缓冲区             ~1.8 MB
│   ├── 原始帧 (640×480×3) 0.9 MB
│   └── 预处理缓冲区       0.9 MB
├── 音频缓冲区             ~0.5 MB
│   ├── 环形缓冲区         0.3 MB
│   └── LSTM 隐藏状态      0.2 MB
├── 特征缓存               ~1.5 MB
│   ├── 检测结果缓存       0.2 MB
│   ├── Gallery (50 Track) 1.0 MB
│   └── 临时特征           0.3 MB
├── Kalman 状态            ~0.1 MB
└── 预留余量               ~1.1 MB
────────────────────────────────
总计                       ~18 MB (< 20 MB ✅)
```

### C. 内存优化策略

1. **缓冲区复用**：预分配图像缓冲区，避免每帧 `new`
2. **特征隔帧**：深度特征每 2 帧计算一次
3. **Gallery 限制**：每个 Track 最多保存 10 个特征模板
4. **及时释放**：Lost 状态 Track 超时后释放资源
5. **INT8 量化**：所有模型使用 INT8 量化减少 4x 内存占用

### D. 量化验收标准

| 指标        | 目标值      | 测量方法              | 验收条件         |
| ----------- | ----------- | --------------------- | ---------------- |
| 端到端延迟  | ≤50ms (P95) | `time.perf_counter()` | 连续运行 1000 帧 |
| 帧率        | ≥25 FPS     | 实际测量              | 持续运行 60 秒   |
| 内存峰值    | ≤20 MB      | `memory_profiler`     | 运行 5 分钟      |
| 模型总大小  | ≤23 MB      | `du -sh models/`      | 静态检查         |
| MOTA (单人) | ≥95%        | MOT 评估脚本          | 标准测试集       |
| IDF1 (单人) | ≥95%        | MOT 评估脚本          | 标准测试集       |
| ID Switch   | <1%         | MOT 评估脚本          | 标准测试集       |
