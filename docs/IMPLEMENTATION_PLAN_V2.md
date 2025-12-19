# 实施计划 v2.1 - 增量迭代版

> **核心原则**：实现一个，测试一个，验证一个，然后串联，然后集成

---

## 📋 文档信息

| 项目 | 内容            |
| ---- | --------------- |
| 版本 | v2.1            |
| 状态 | 已审核          |
| 作者 | Claude 4.5 Opus |
| 日期 | 2025-12-19      |

---

## 🎯 项目目标

**最终目标**：端到端目标跟随应用

- 输入：摄像头视频流 / 视频文件
- 输出：带标注的视频画面（目标框、ID、置信度、质量分数等）
- 交互：支持手势/语音启停

**当前阶段目标**：PC 原型验证，准确率最大化

---

## 🔄 增量迭代原则

### 每个迭代的交付标准

```
✅ 独立可运行：单独运行该模块，有明确输入输出
✅ 可量化验证：有具体的验收指标和测试用例
✅ 有 Demo 演示：支持摄像头和视频文件两种输入
✅ 可重复验证：使用标准测试数据，结果可复现
```

### Demo 统一接口规范

**所有 Demo 必须支持两种输入模式**：

```bash
# 摄像头模式 (交互演示)
uv run python demo/xxx.py --camera 0

# 视频文件模式 (可重复验证)
uv run python demo/xxx.py --video data/test_video.mp4

# 图片模式 (快速测试)
uv run python demo/xxx.py --image data/test.jpg
```

### 迭代执行流程

```
1. 模型下载 → 2. 模型验证(能加载/能推理) → 3. 模块实现 → 4. 单元测试 → 5. Demo 验证 → 6. 性能测量
```

---

## 📦 迭代 0：环境与测试数据 (0.5天)

### 目标

建立项目骨架，准备测试数据，验证基础环境可用。

### 任务清单

| ID   | 任务               | 输出                     | 验收标准              | 状态 |
| ---- | ------------------ | ------------------------ | --------------------- | ---- |
| I0-1 | 初始化项目结构     | `pyproject.toml`         | `uv sync` 成功        | ⬜    |
| I0-2 | 基础依赖安装       | numpy/opencv/onnxruntime | `import` 成功         | ⬜    |
| I0-3 | 创建视频读取 Demo  | `demo/video_capture.py`  | 摄像头/视频文件都能读 | ⬜    |
| I0-4 | 日志模块           | `src/utils/logger.py`    | 日志输出正常          | ⬜    |
| I0-5 | 配置加载模块       | `src/utils/config.py`    | YAML 配置可加载       | ⬜    |
| I0-6 | **准备测试数据集** | `data/` 目录             | 见下方数据要求        | ⬜    |

### 测试数据要求 (I0-6)

```
data/
├── images/
│   ├── single_person_front.jpg    # 单人正脸
│   ├── single_person_side.jpg     # 单人侧脸
│   ├── single_person_back.jpg     # 单人背面
│   ├── multi_person.jpg           # 多人场景
│   └── no_person.jpg              # 无人场景
├── videos/
│   ├── single_person_walk.mp4     # 单人行走 (≥10秒)
│   ├── single_person_turn.mp4     # 单人转身 (≥10秒)
│   └── multi_person_cross.mp4     # 多人交叉 (≥15秒)
└── README.md                      # 数据说明
```

**数据来源**：
- 自行录制 (推荐，场景可控)
- 或从 MOT17/COCO 截取

### 验收 Demo

```bash
# 摄像头模式
uv run python demo/video_capture.py --camera 0

# 视频文件模式
uv run python demo/video_capture.py --video data/videos/single_person_walk.mp4

# 预期: 显示画面，按 q 退出，显示 FPS
```

### 交付物

- ✅ 能显示摄像头/视频画面的 Demo
- ✅ 项目可正常 `uv sync`
- ✅ 测试数据集就绪

---

## 📦 迭代 1：人脸检测独立验证 (0.5天)

### 目标

验证 UltraFace 模型可用，单独跑通人脸检测。

### 前置条件

- 迭代 0 完成
- 测试数据就绪

### 任务清单

| ID   | 任务               | 输出                            | 验收标准            | 状态 |
| ---- | ------------------ | ------------------------------- | ------------------- | ---- |
| I1-1 | **下载并验证模型** | `models/ultraface.onnx`         | 能加载，能推理      | ⬜    |
| I1-2 | 实现人脸检测器     | `src/detector/face_detector.py` | 类实例化成功        | ⬜    |
| I1-3 | 单帧测试 (图片)    | -                               | 测试图片检测出人脸  | ⬜    |
| I1-4 | **性能实测**       | 性能报告                        | 记录实际延迟        | ⬜    |
| I1-5 | 视频 Demo (双模式) | `demo/face_detection.py`        | 摄像头/视频都能检测 | ⬜    |

### 模型验证步骤 (I1-1)

```python
# 必须执行的验证代码
import onnxruntime as ort
import numpy as np

# 1. 加载模型
session = ort.InferenceSession("models/ultraface.onnx")
print(f"✓ 模型加载成功")

# 2. 检查输入输出
print(f"输入: {session.get_inputs()[0].name}, shape={session.get_inputs()[0].shape}")
print(f"输出: {[o.name for o in session.get_outputs()]}")

# 3. 测试推理
dummy_input = np.random.randn(1, 3, 240, 320).astype(np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: dummy_input})
print(f"✓ 推理成功, 输出 shape: {[o.shape for o in outputs]}")
```

### 验收 Demo

```bash
# 图片测试
uv run python demo/face_detection.py --image data/images/single_person_front.jpg

# 视频测试 (可重复验证)
uv run python demo/face_detection.py --video data/videos/single_person_walk.mp4

# 摄像头测试
uv run python demo/face_detection.py --camera 0
```

### 量化验收指标

| 指标     | 目标值 | **实测值** | 测试方法              |
| -------- | ------ | ---------- | --------------------- |
| 检测延迟 | <15ms  | _待填写_   | `time.perf_counter()` |
| 内存占用 | <50MB  | _待填写_   | `psutil`              |
| 正脸检测 | >90%   | _待填写_   | 测试图片验证          |

### 降级方案

如果延迟超标：
1. **方案 A**：降低输入分辨率 320×240 → 256×192
2. **方案 B**：换用 YuNet (更轻量)
3. **方案 C**：标记阻塞，调整总体延迟预算

---

## 📦 迭代 2：人体检测独立验证 (0.5天)

### 目标

验证 YOLO-FastestV2 / FastestDet 模型可用。

### 前置条件

- 迭代 0 完成

### 任务清单

| ID   | 任务               | 输出                            | 验收标准           | 状态 |
| ---- | ------------------ | ------------------------------- | ------------------ | ---- |
| I2-1 | **下载并验证模型** | `models/yolo_fastestv2.onnx`    | 能加载，能推理     | ⬜    |
| I2-2 | 实现人体检测器     | `src/detector/body_detector.py` | 类实例化成功       | ⬜    |
| I2-3 | 单帧测试           | -                               | 测试图片检测出人体 | ⬜    |
| I2-4 | **性能实测**       | 性能报告                        | 记录实际延迟       | ⬜    |
| I2-5 | 视频 Demo          | `demo/body_detection.py`        | 双模式支持         | ⬜    |

### 量化验收指标

| 指标     | 目标值 | **实测值** | 测试方法 |
| -------- | ------ | ---------- | -------- |
| 检测延迟 | <20ms  | _待填写_   | 计时     |
| 内存占用 | <50MB  | _待填写_   | profiler |
| 检测率   | >85%   | _待填写_   | 测试集   |

### 降级方案

如果 YOLO-FastestV2 不可用：
1. **方案 A**：使用 FastestDet (PINTO Zoo)
2. **方案 B**：使用 NanoDet
3. **方案 C**：使用 MobileNet-SSD

---

## 📦 迭代 3：双检测器串联 (0.5天)

### 目标

同时运行人脸+人体检测，验证总延迟。

### 前置条件

- 迭代 1、2 完成
- 两个检测器性能实测值已知

### 任务清单

| ID   | 任务             | 输出                               | 验收标准          | 状态 |
| ---- | ---------------- | ---------------------------------- | ----------------- | ---- |
| I3-1 | 检测器管理类     | `src/detector/detector_manager.py` | 统一接口          | ⬜    |
| I3-2 | 人脸人体关联算法 | 算法逻辑                           | 人脸框在人体框内  | ⬜    |
| I3-3 | 双检测 Demo      | `demo/dual_detection.py`           | 人脸+人体同时显示 | ⬜    |
| I3-4 | **总延迟实测**   | 性能报告                           | 记录串行/并行延迟 | ⬜    |

### 验收 Demo

```bash
uv run python demo/dual_detection.py --video data/videos/single_person_walk.mp4
# 预期:
# - 人体框(蓝) + 人脸框(绿)
# - 关联的人脸人体用连线表示
# - 显示各模块延迟分解
# - 显示总 FPS
```

### 量化验收指标

| 指标         | 目标值                | **实测值** |
| ------------ | --------------------- | ---------- |
| 双检测总延迟 | <30ms (或 I1+I2 实测) | _待填写_   |
| 关联准确率   | >95%                  | _待填写_   |

---

## 📦 迭代 4：质量评估模块 (0.5天)

### 目标

实现人脸/人体质量评估，无需额外模型。

### 前置条件

- 迭代 3 完成

### 任务清单

| ID   | 任务          | 输出                          | 验收标准         | 状态 |
| ---- | ------------- | ----------------------------- | ---------------- | ---- |
| I4-1 | 人脸质量评估  | `src/quality/face_quality.py` | 返回 [0,1] 分数  | ⬜    |
| I4-2 | 人体质量评估  | `src/quality/body_quality.py` | 返回 [0,1] 分数  | ⬜    |
| I4-3 | 质量显示 Demo | `demo/quality_demo.py`        | 框颜色按质量变化 | ⬜    |
| I4-4 | 质量阈值调参  | 配置文件更新                  | 找到合适阈值     | ⬜    |

### 验收 Demo

```bash
uv run python demo/quality_demo.py --video data/videos/single_person_turn.mp4
# 预期:
# - 检测框颜色: 红(低) → 黄(中) → 绿(高)
# - 左上角显示质量分数
# - 正脸时绿色，侧脸/背面时红色
```

### 量化验收指标

| 指标              | 目标值 | **实测值** |
| ----------------- | ------ | ---------- |
| 质量计算延迟      | <5ms   | _待填写_   |
| 正脸质量分数      | >0.7   | _待填写_   |
| 侧脸/背面质量分数 | <0.4   | _待填写_   |

---

## 📦 迭代 5：人脸特征提取验证 (0.5天)

### 目标

验证 MobileFaceNet 特征提取。

### 前置条件

- 迭代 4 完成

### 任务清单

| ID   | 任务               | 输出                          | 验收标准           | 状态 |
| ---- | ------------------ | ----------------------------- | ------------------ | ---- |
| I5-1 | **下载并验证模型** | `models/mobilefacenet.onnx`   | 能加载，能推理     | ⬜    |
| I5-2 | 实现人脸编码器     | `src/feature/face_encoder.py` | 返回 128-d 向量    | ⬜    |
| I5-3 | **相似度验证**     | 测试报告                      | 同人>0.6, 异人<0.4 | ⬜    |
| I5-4 | 特征匹配 Demo      | `demo/face_matching.py`       | 点击选择目标       | ⬜    |

### 相似度验证方法 (I5-3)

```python
# 使用测试图片验证
# 1. 同一人不同帧 → 计算相似度，应 >0.6
# 2. 不同人 → 计算相似度，应 <0.4
# 3. 记录区分度 = 同人均值 - 异人均值
```

### 验收 Demo

```bash
uv run python demo/face_matching.py --video data/videos/multi_person_cross.mp4
# 预期:
# - 点击选择目标人脸
# - 持续显示该人脸与目标的相似度
# - 同一人保持 >0.6
```

### 量化验收指标

| 指标         | 目标值 | **实测值** |
| ------------ | ------ | ---------- |
| 特征提取延迟 | <10ms  | _待填写_   |
| 同一人相似度 | >0.6   | _待填写_   |
| 不同人相似度 | <0.4   | _待填写_   |
| 区分度       | >0.3   | _待填写_   |

### 降级方案

如果 MobileFaceNet 精度不够：
1. **方案 A**：使用 ArcFace-MobileNet
2. **方案 B**：降低相似度阈值要求

---

## 📦 迭代 6：人体特征提取验证 (0.5天)

### 目标

验证 OSNet ReID 特征提取。

### 前置条件

- 迭代 4 完成

### 任务清单

| ID   | 任务               | 输出                          | 验收标准         | 状态 |
| ---- | ------------------ | ----------------------------- | ---------------- | ---- |
| I6-1 | **下载并验证模型** | `models/osnet.onnx`           | 能加载，能推理   | ⬜    |
| I6-2 | 实现人体编码器     | `src/feature/body_encoder.py` | 返回 256-d 向量  | ⬜    |
| I6-3 | 相似度验证         | 测试报告                      | 同人>0.5         | ⬜    |
| I6-4 | **背部跟踪测试**   | -                             | 转身后仍能匹配   | ⬜    |
| I6-5 | ReID Demo          | `demo/body_reid.py`           | 选择目标持续跟踪 | ⬜    |

### 验收 Demo

```bash
uv run python demo/body_reid.py --video data/videos/single_person_turn.mp4
# 预期:
# - 选择目标后，正面/侧面/背面都能持续标注
# - 显示 ReID 相似度分数
```

---

## 📦 迭代 7：Kalman 滤波器验证 (0.5天)

### 目标

验证 Kalman 轨迹预测。

### 前置条件

- 迭代 3 完成

### 任务清单

| ID   | 任务               | 输出                     | 验收标准               | 状态 |
| ---- | ------------------ | ------------------------ | ---------------------- | ---- |
| I7-1 | 实现 Kalman 滤波器 | `src/tracking/kalman.py` | predict/update 可用    | ⬜    |
| I7-2 | 单目标预测测试     | -                        | 预测框与实际偏差 <20px | ⬜    |
| I7-3 | 遮挡预测测试       | -                        | 遮挡 10 帧后位置合理   | ⬜    |
| I7-4 | Kalman Demo        | `demo/kalman_demo.py`    | 可视化预测轨迹         | ⬜    |

### 验收 Demo

```bash
uv run python demo/kalman_demo.py --video data/videos/single_person_walk.mp4
# 预期:
# - 检测框(实线) + 预测框(虚线)
# - 预测框略微超前于检测框
# - 手动遮挡时预测框持续移动
```

---

## 📦 迭代 7.5：检测+特征 全流程串联 (0.5天) 🆕

### 目标

在进入 MVP 之前，验证 检测→质量→特征 完整流程。

### 前置条件

- 迭代 5、6、7 完成

### 任务清单

| ID     | 任务                | 输出                       | 验收标准         | 状态 |
| ------ | ------------------- | -------------------------- | ---------------- | ---- |
| I7.5-1 | 检测+质量+特征 串联 | `src/pipeline/feature.py`  | 一帧输出完整特征 | ⬜    |
| I7.5-2 | 全流程延迟测试      | 性能报告                   | 总延迟 <40ms     | ⬜    |
| I7.5-3 | 特征流水线 Demo     | `demo/feature_pipeline.py` | 显示所有中间结果 | ⬜    |

### 验收 Demo

```bash
uv run python demo/feature_pipeline.py --video data/videos/single_person_walk.mp4
# 预期:
# - 显示检测框
# - 显示质量分数
# - 显示人脸/人体特征向量维度
# - 显示各阶段延迟分解
# - 总延迟 <40ms
```

### 量化验收指标

| 指标           | 目标值 | **实测值** |
| -------------- | ------ | ---------- |
| 全流程延迟     | <40ms  | _待填写_   |
| 人脸特征可用率 | >70%   | _待填写_   |
| 人体特征可用率 | >90%   | _待填写_   |

### 意义

**这是迭代 8 之前的最后一道门槛**，确保所有模块能协同工作。

---

## 📦 迭代 8：单目标跟踪 MVP (1天)

### 目标

实现最小可用的单目标跟踪系统。

### 前置条件

- 迭代 7.5 完成
- 全流程延迟 <40ms

### 任务清单

| ID   | 任务           | 输出                             | 验收标准         | 状态 |
| ---- | -------------- | -------------------------------- | ---------------- | ---- |
| I8-1 | Track 数据结构 | `src/core/types.py`              | Track 类定义     | ⬜    |
| I8-2 | 简单匹配器     | `src/tracking/simple_matcher.py` | 特征+IoU 匹配    | ⬜    |
| I8-3 | 单目标跟踪器   | `src/tracker_simple.py`          | 主循环逻辑       | ⬜    |
| I8-4 | 单目标 Demo    | `demo/single_target_tracking.py` | 点击选择目标跟踪 | ⬜    |
| I8-5 | 丢失恢复验证   | -                                | 短暂遮挡后恢复   | ⬜    |

### 验收 Demo

```bash
uv run python demo/single_target_tracking.py --video data/videos/single_person_walk.mp4
# 预期:
# - 点击选择目标，自动跟踪
# - 显示目标框 + ID
# - 短暂遮挡(2-3秒)后能恢复
# - 显示跟踪状态(正常/遮挡/丢失)
# - 显示实时置信度
```

### 量化验收指标

| 场景                | 指标       | 目标值 | **实测值** |
| ------------------- | ---------- | ------ | ---------- |
| 单人无遮挡          | 跟踪成功率 | >95%   | _待填写_   |
| 单人短暂遮挡 (2-3s) | 恢复成功率 | >80%   | _待填写_   |
| 端到端延迟          | 总延迟     | <50ms  | _待填写_   |

### 🎯 这是第一个可交付的 MVP！

---

## 📦 迭代 9：多目标支持 (1天)

### 目标

扩展为多目标跟踪。

### 前置条件

- 迭代 8 完成并验收

### 任务清单

| ID   | 任务           | 输出                            | 验收标准       | 状态 |
| ---- | -------------- | ------------------------------- | -------------- | ---- |
| I9-1 | 轨迹管理器     | `src/tracking/manager.py`       | 多 Track 管理  | ⬜    |
| I9-2 | Hungarian 匹配 | `src/tracking/matching.py`      | 一对一匹配     | ⬜    |
| I9-3 | ID 分配逻辑    | -                               | 不冲突、不跳号 | ⬜    |
| I9-4 | 多目标 Demo    | `demo/multi_target_tracking.py` | 自动跟踪所有人 | ⬜    |

### 验收 Demo

```bash
uv run python demo/multi_target_tracking.py --video data/videos/multi_person_cross.mp4
# 预期:
# - 自动检测并跟踪所有人
# - 每人有独立 ID
# - 交叉后 ID 不混淆
```

---

## 📦 迭代 10：三级级联匹配 (1天)

### 目标

实现完整的三级级联匹配算法，降低 ID Switch。

### 前置条件

- 迭代 9 完成

### 任务清单

| ID    | 任务                   | 输出          | 验收标准      | 状态 |
| ----- | ---------------------- | ------------- | ------------- | ---- |
| I10-1 | Level-1 高置信人脸匹配 | `matching.py` | 人脸优先      | ⬜    |
| I10-2 | Level-2 多特征融合匹配 | `matching.py` | 自适应权重    | ⬜    |
| I10-3 | Level-3 宽松匹配       | `matching.py` | 待确认机制    | ⬜    |
| I10-4 | 交叉场景测试           | -             | ID Switch <5% | ⬜    |

### 验收 Demo

```bash
uv run python demo/cascade_matching_demo.py --video data/videos/multi_person_cross.mp4
# 预期:
# - 显示匹配级别 (L1/L2/L3)
# - 多人交叉场景 ID 稳定
```

---

## 📦 迭代 11：端到端系统集成 (1天)

### 目标

完整的目标跟随应用。

### 前置条件

- 迭代 10 完成

### 任务清单

| ID    | 任务         | 输出                         | 验收标准     | 状态 |
| ----- | ------------ | ---------------------------- | ------------ | ---- |
| I11-1 | 可视化模块   | `src/visualization/`         | 完整显示逻辑 | ⬜    |
| I11-2 | 状态机集成   | `src/core/state_machine.py`  | 状态转换正确 | ⬜    |
| I11-3 | 调试面板     | `src/visualization/debug.py` | 实时显示权重 | ⬜    |
| I11-4 | 配置热加载   | `config/tracking.yaml`       | 参数可调     | ⬜    |
| I11-5 | 最终集成测试 | `app/target_following.py`    | 全场景通过   | ⬜    |

### 输出

```bash
uv run python app/target_following.py --video data/videos/multi_person_cross.mp4
# 或
uv run python app/target_following.py --camera 0

# 预期输出:
# - 人脸检测框 (绿色)
# - 人体检测框 (蓝色)
# - 目标 ID
# - 置信度
# - 质量分数
# - 跟踪状态
# - FPS
# - 延迟分解
```

---

## 🎨 可视化规格 (迭代 8-11 通用)

### 状态机定义

| 状态         | 颜色 | 含义             | 转换条件             |
| ------------ | ---- | ---------------- | -------------------- |
| `INIT`       | 灰色 | 等待选择目标     | 用户点击/检测到人    |
| `TRACKING`   | 绿色 | 正在跟踪         | 匹配分数 > threshold |
| `LOST`       | 黄色 | 目标丢失，预测中 | 连续 N 帧无匹配      |
| `RECOVERING` | 橙色 | 尝试重识别       | 检测到候选目标       |
| `FAILED`     | 红色 | 跟踪失败         | 丢失超过 timeout     |

### 检测框显示规则

| 框类型        | 颜色 | 线宽 | 线型 | 显示优先级 |
| ------------- | ---- | ---- | ---- | ---------- |
| `target_body` | 绿色 | 3    | 实线 | 5 (最高)   |
| `target_face` | 青色 | 2    | 实线 | 4          |
| `predict`     | 洋红 | 2    | 虚线 | 3          |
| `other_body`  | 灰色 | 1    | 实线 | 2          |
| `other_face`  | 灰色 | 1    | 实线 | 1 (最低)   |

### 显示模式

| 模式      | 快捷键 | 内容                  |
| --------- | ------ | --------------------- |
| `MINIMAL` | M      | 只显示目标框 + 状态   |
| `NORMAL`  | N      | 所有检测框 + 基本信息 |
| `DEBUG`   | D      | 完整调试面板          |

### 调试面板内容

```
┌─ Debug Panel ─────────────────────────┐
│ 🔍 Detection                          │
│   Face: 3 detected, 1 target          │
│   Body: 4 detected, 1 target          │
│                                       │
│ 📊 Matching Scores                    │
│   Face Feature: 0.872 (w=0.6)         │
│   Body Feature: 0.734 (w=0.3)         │
│   IoU Overlap:  0.891 (w=0.1)         │
│   ─────────────────────               │
│   Final Score:  0.841                 │
│                                       │
│ 🎯 Kalman Prediction                  │
│   Predicted: (412, 289)               │
│   Actual:    (418, 292)               │
│   Error:     6.7 px                   │
│                                       │
│ ⏱️ Latency Breakdown                  │
│   Face Det:   8.2 ms                  │
│   Body Det:   12.1 ms                 │
│   Feature:    6.5 ms                  │
│   Matching:   2.1 ms                  │
│   Total:      28.9 ms                 │
│                                       │
│ 📈 Track History (30 frames)          │
│   ████████████░░░░ Track: 80%         │
│   ░░░░░░░░░░░░████ Lost:  20%         │
└───────────────────────────────────────┘
```

### 融合权重配置

```yaml
# config/tracking.yaml
matching:
  weights:
    face_feature: 0.6    # 人脸特征权重
    body_feature: 0.3    # 人体特征权重
    iou_overlap: 0.1     # IoU 重叠权重
  
  thresholds:
    match_confirm: 0.7   # 确认匹配阈值
    match_tentative: 0.5 # 待确认匹配阈值
    face_quality: 0.6    # 人脸质量阈值

tracking:
  lost_timeout: 30       # 丢失超时帧数
  predict_max: 10        # 最大预测帧数
  
kalman:
  process_noise: 0.01    # 过程噪声
  measurement_noise: 0.1 # 测量噪声
```

### 快捷键汇总

| 快捷键  | 功能                |
| ------- | ------------------- |
| `M`     | 切换到 MINIMAL 模式 |
| `N`     | 切换到 NORMAL 模式  |
| `D`     | 切换到 DEBUG 模式   |
| `B`     | 显示/隐藏非目标框   |
| `P`     | 显示/隐藏预测框     |
| `Q`     | 退出程序            |
| `S`     | 截图保存            |
| `R`     | 重置跟踪            |
| `Space` | 暂停/继续           |

---

## 📊 迭代总览图 (更新)

```
迭代 0: 环境 + 测试数据
    │
    ├── 迭代 1: 人脸检测 (模型验证优先)
    │                     │
    ├── 迭代 2: 人体检测 (模型验证优先)
    │                     │
    │                     ▼
    │               迭代 3: 双检测串联
    │                     │
    │                     ▼
    │               迭代 4: 质量评估
    │                     │
    │         ┌───────────┴───────────┐
    │         ▼                       ▼
    │   迭代 5: 人脸特征        迭代 6: 人体特征
    │         │                       │
    │         └───────────┬───────────┘
    │                     ▼
    │               迭代 7: Kalman
    │                     │
    │                     ▼
    │         迭代 7.5: 全流程串联 🆕 ← 集成前验证
    │                     │
    │                     ▼
    │               迭代 8: 单目标 MVP ⭐
    │                     │
    │                     ▼
    │               迭代 9: 多目标
    │                     │
    │                     ▼
    │               迭代 10: 三级级联
    │                     │
    │                     ▼
    │               迭代 11: 端到端集成
    │
    └── 后续迭代: 手势/语音控制 (可并行)
```

---

## 🚦 当前状态

**当前迭代**: 迭代 0 - 环境与测试数据

**下一个任务**: I0-1 初始化项目结构

**执行者**: Gemini 3 Pro

---

## ⚠️ 风险与降级策略

| 风险       | 触发条件          | 降级策略                           |
| ---------- | ----------------- | ---------------------------------- |
| 模型不可用 | 下载失败/格式错误 | 使用备选模型 (见各迭代降级方案)    |
| 延迟超标   | 实测延迟 >目标×2  | 降低分辨率 / 换轻量模型 / 调整预算 |
| 精度不够   | 相似度区分度 <0.2 | 调整阈值 / 换模型 / 增加特征       |
| 集成问题   | 迭代 8 失败       | 回退到迭代 7.5，逐步排查           |

---

## 📝 迭代执行 Checklist

每个迭代完成前，必须检查：

- [ ] 模型已实际下载并验证 (涉及模型的迭代)
- [ ] Demo 支持 --video 和 --camera 两种模式
- [ ] 性能指标已实测并填入表格
- [ ] 测试数据可重复验证
- [ ] 问题/风险已记录
- [ ] 下一迭代前置条件确认
