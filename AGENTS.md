# AGENTS.md - AI Agent 开发指南

本文档为 AI Agent（如 GitHub Copilot、Claude 等）提供项目背景和开发规范，帮助 Agent 更好地理解和协助开发此项目。

---

## 📋 项目概述

这是一个运行在 **PiMCHIP-S300** 边缘 AI 芯片上的多模态目标追踪系统，主要用于机器人/无人机的目标跟踪场景。

| 项目信息 | 内容                            |
| -------- | ------------------------------- |
| 项目名称 | PiMCHIP-S300 多模态目标追踪系统 |
| 版本     | v1.0                            |
| 阶段     | PC原型验证                      |
| 目标     | 准确率最大化                    |

### 核心约束

| 约束项     | 限制值    | 说明                     |
| ---------- | --------- | ------------------------ |
| 总模型大小 | ≤23 MB    | INT8 量化后              |
| 算力预算   | ≤100 GOPS | 峰值 221 GOPS，余量 ~55% |
| 内存限制   | ≤20 MB    | PSRAM 总量 32MB          |
| 端到端延迟 | ≤50 ms    | 实时性要求               |
| 帧率目标   | 30 FPS    | 输入帧率                 |

---

## 🏗️ 六层流水线架构

### 架构总览

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                        VIDEO INPUT (30 FPS, 640×480)                             │
└──────────────────────────────────────────────────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│   LAYER 1A: 人脸检测            │       │   LAYER 1B: 人体检测            │
│   UltraFace (320×240)           │       │   YOLO-FastestV2 (320×320)      │
└───────────────┬─────────────────┘       └───────────────┬─────────────────┘
                │                                         │
                ▼                                         ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│   LAYER 2A: 人脸质量评估        │       │   LAYER 2B: 人体质量评估        │
│   q_f = 0.35×geo + 0.35×clr     │       │   q_b = 0.25×area + 0.40×comp   │
│         + 0.30×occ              │       │         + 0.20×blur + 0.15×ar   │
└───────────────┬─────────────────┘       └───────────────┬─────────────────┘
                │                                         │
                ▼                                         ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│   LAYER 3A: 人脸特征            │       │   LAYER 3B: 人体特征            │
│   MobileFaceNet (128-d)         │       │   OSNet-x0.25 (256-d)           │
│   每2帧执行                      │       │   + 颜色直方图 (48-d)           │
└───────────────┬─────────────────┘       │   + LBP纹理 (16-d)              │
                │                         │   + 几何特征 (8-d)              │
                │                         │   每2帧执行                      │
                │                         └───────────────┬─────────────────┘
                │                                         │
                └─────────────────┬───────────────────────┘
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│   LAYER 4: 轨迹预测层                                                            │
│   Kalman Filter: State = [u, v, s, r, u̇, v̇, ṡ]                                  │
│   Mahalanobis Gating: threshold = 9.488 (χ² 95%, df=4)                           │
└──────────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│   LAYER 5: 三级级联匹配                                                          │
│   Level 1: 高置信人脸匹配 → Level 2: 多特征联合匹配 → Level 3: 宽松匹配          │
└──────────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│   LAYER 6: 轨迹管理层                                                            │
│   Track State Machine | Appearance Gallery | Lost Recovery                       │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 模块职责

| 层级    | 模块     | 路径                            | 职责                            |
| ------- | -------- | ------------------------------- | ------------------------------- |
| Layer 1 | 人脸检测 | `src/detector/face_detector.py` | UltraFace 推理，输出人脸框      |
| Layer 1 | 人体检测 | `src/detector/body_detector.py` | YOLO-FastestV2 推理，输出人体框 |
| Layer 2 | 人脸质量 | `src/quality/face_quality.py`   | 计算 q_face 质量分数            |
| Layer 2 | 人体质量 | `src/quality/body_quality.py`   | 计算 q_body 质量分数            |
| Layer 3 | 人脸特征 | `src/feature/face_encoder.py`   | MobileFaceNet 128-d 向量        |
| Layer 3 | 人体特征 | `src/feature/body_encoder.py`   | OSNet-x0.25 256-d 向量          |
| Layer 3 | 传统特征 | `src/feature/traditional.py`    | 颜色直方图、LBP、几何特征       |
| Layer 4 | Kalman   | `src/tracking/kalman.py`        | 状态预测与更新                  |
| Layer 5 | 级联匹配 | `src/tracking/matching.py`      | 三级级联匹配算法                |
| Layer 6 | 轨迹管理 | `src/tracking/manager.py`       | ID 分配、丢失恢复               |
| 主入口  | 追踪器   | `src/tracker.py`                | 主处理循环                      |

---

## 📐 关键算法参数

### 1. 质量评分权重

```python
# 人脸质量 (Layer 2A)
q_face = 0.35 * q_geometry + 0.35 * q_clarity + 0.30 * q_occlusion

# 人体质量 (Layer 2B)
q_body = 0.25 * q_area_ratio + 0.40 * q_completeness + 0.20 * q_blur + 0.15 * q_aspect_ratio
```

### 2. 质量驱动的自适应权重

```python
def adaptive_feature_weights(face_quality: float, body_quality: float, velocity: float) -> dict:
    """
    根据质量分数动态调整特征融合权重。
    
    Returns:
        dict: {'face': w_f, 'reid': w_r, 'motion': w_m}
    """
    if face_quality >= 0.8:
        # 高质量人脸：强化人脸特征权重
        return {'face': 0.55, 'reid': 0.30, 'motion': 0.15}
    elif face_quality < 0.5 and body_quality >= 0.7:
        # 人脸不可用，人体清晰：强化 ReID
        return {'face': 0.15, 'reid': 0.55, 'motion': 0.30}
    elif velocity > VELOCITY_THRESHOLD:
        # 快速运动：强化运动预测
        return {'face': 0.20, 'reid': 0.30, 'motion': 0.50}
    else:
        # 默认权重
        return {'face': 0.35, 'reid': 0.40, 'motion': 0.25}
```

### 3. 三级级联匹配 (Layer 5)

```python
# Level 1: 高置信人脸匹配
MIN_FACE_QUALITY = 0.7
FACE_COSINE_DISTANCE_THRESHOLD = 0.30  # 即 1-similarity

# Level 2: 多特征联合匹配
# 代价矩阵: C = w_face × d_face + w_reid × d_reid + w_motion × d_motion
LEVEL2_COST_THRESHOLD = 0.50

# Level 3: 宽松匹配
# 阈值放宽，需连续 5 帧确认
LEVEL3_COST_THRESHOLD = 0.70
TENTATIVE_CONFIRM_FRAMES = 5
CONFIDENCE_THRESHOLD = 0.65
```

### 4. Kalman 状态

```python
# 状态向量 [中心x, 中心y, 面积, 宽高比, dx, dy, ds]
state = [u, v, s, r, u_dot, v_dot, s_dot]

# 马氏距离门控阈值 (χ² 95%, df=4)
GATING_THRESHOLD = 9.488

# 备选阈值
GATING_THRESHOLD_99 = 13.277  # 99% confidence
```

### 5. 轨迹管理参数 (Layer 6)

```python
# 外观库配置
FACE_GALLERY_SIZE = 8      # 人脸 embedding 数量
BODY_GALLERY_SIZE = 15     # 人体 embedding 数量
EMA_ALPHA = 0.85           # 外观更新平滑系数
FACE_UPDATE_QUALITY = 0.75 # 人脸质量门控更新阈值
BODY_UPDATE_QUALITY = 0.60 # 人体质量门控更新阈值

# 丢失处理
SHORT_TERM_LOST_FRAMES = 15  # Kalman 预测维持
LONG_TERM_LOST_FRAMES = 30   # 触发全局 ReID / 删除
REID_RECOVERY_THRESHOLD = 0.5  # ReID恢复最低相似度
```

### 6. 骨架模块启用条件

```python
def should_enable_pose(tracks: List, detections: List) -> bool:
    """
    触发条件（满足任一）:
    1. 检测框 IoU > 0.5 的目标对数 ≥ 2
    2. 任一轨迹连续 3 帧置信度 < 0.5
    3. 新目标进入且与现有轨迹 IoU > 0.4
    """
    overlap_pairs = count_high_iou_pairs(detections, threshold=0.5)
    low_conf_tracks = count_low_confidence_tracks(tracks, threshold=0.5, frames=3)
    new_target_overlap = check_new_target_overlap(tracks, detections, threshold=0.4)
    
    return overlap_pairs >= 2 or low_conf_tracks > 0 or new_target_overlap
```

---

## 🔧 开发规范

### 代码风格

```python
# 使用类型注解
def compute_quality(
    bbox: np.ndarray,
    image: np.ndarray,
    occlusion_mask: Optional[np.ndarray] = None
) -> float:
    """
    计算检测框质量分数。
    
    Args:
        bbox: 边界框 [x1, y1, x2, y2]
        image: 原始图像
        occlusion_mask: 可选的遮挡掩码
        
    Returns:
        质量分数 [0, 1]
    """
    pass
```

### 性能优先原则

1. **避免不必要的内存分配**：复用 buffer
2. **使用 NumPy 向量化**：避免 Python 循环
3. **INT8 推理**：所有深度模型使用 INT8
4. **批处理**：尽可能批量推理
5. **隔帧执行**：Deep 特征每 2 帧计算

### 嵌入式适配

```python
# ❌ 避免
result = [process(x) for x in large_list]

# ✅ 推荐
result = np.empty(len(large_list))
for i, x in enumerate(large_list):
    result[i] = process(x)
```

---

## 🧪 测试要求

### 单元测试覆盖

- 每个模块至少 80% 代码覆盖率
- 边界条件测试（空输入、极端值）
- 性能基准测试

### 测试验证思路

```
模块级验证 → 小应用验证 → 大应用验证 → 完整应用验证
```

1. **模块级验证**: 单个模块功能正确性
2. **小应用验证**: 2-3个模块组合验证
3. **大应用验证**: 子系统集成测试
4. **完整应用验证**: 端到端系统测试

### 测试命名规范

```python
def test_kalman_predict_returns_valid_state():
    """Kalman 预测返回有效状态向量"""
    pass

def test_cascade_matcher_level1_high_quality_face():
    """级联匹配 Level 1 处理高质量人脸"""
    pass

def test_tracker_handles_lost_recovery():
    """轨迹管理器处理丢失恢复"""
    pass
```

---

## 📦 依赖管理

项目使用 **UV** 管理 Python 依赖：

```bash
# 添加依赖
uv add numpy opencv-python onnxruntime

# 添加开发依赖
uv add --dev pytest pytest-cov ruff mypy

# 同步环境
uv sync
```

### 核心依赖

| 包            | 版本  | 用途       |
| ------------- | ----- | ---------- |
| numpy         | ≥1.21 | 数值计算   |
| opencv-python | ≥4.5  | 图像处理   |
| onnxruntime   | ≥1.12 | 模型推理   |
| scipy         | ≥1.7  | 匈牙利算法 |
| scikit-image  | ≥0.19 | 图像特征   |
| pyyaml        | ≥6.0  | 配置文件   |

---

## 🚨 常见问题

### Q1: 模型推理慢怎么办？

1. 确认使用 INT8 量化模型
2. 检查 ONNX Runtime 执行提供者
3. 启用隔帧策略（Deep 特征每 2 帧）
4. 考虑输入分辨率降采样

### Q2: ID Switch 频繁？

1. 增加确认帧数（当前 5 帧）
2. 检查质量评分权重是否合理
3. 扩大外观库容量（人脸 8，人体 15）
4. 启用骨架辅助（重叠场景）

### Q3: 内存不足？

1. 减少外观库大小
2. 降低批处理大小
3. 启用跳帧策略

### Q4: 延迟超过 50ms？

1. 检查是否所有模型都是 INT8
2. 启用异步流水线
3. 减少级联匹配层级
4. 关闭骨架模块

---

## 📝 提交规范

### Commit Message 格式

```
<type>(<scope>): <description>

[optional body]

[optional footer]
```

### Type 类型

| Type     | 说明     |
| -------- | -------- |
| feat     | 新功能   |
| fix      | Bug 修复 |
| perf     | 性能优化 |
| refactor | 重构     |
| test     | 测试     |
| docs     | 文档     |

### 示例

```
feat(tracking): implement cascade matching

- Add Level 1 high-confidence face matching
- Add Level 2 multi-feature Hungarian matching
- Add Level 3 tentative matching with confirmation

Closes #123
```

---

## 🤖 Agent 协作指南

### 上下文理解

当修改代码时，Agent 应理解：

1. **性能敏感**：这是嵌入式系统，每个操作都需考虑性能
2. **资源受限**：内存和算力有严格上限
3. **实时要求**：延迟必须控制在 50ms 内
4. **多模态融合**：人脸和人体特征需要协同工作
5. **质量驱动**：权重根据质量分数动态调整

### 代码生成原则

1. **优先使用 NumPy**：避免纯 Python 实现
2. **添加类型注解**：提高代码可读性
3. **编写文档字符串**：说明参数和返回值
4. **考虑边界情况**：空输入、异常值
5. **保持模块解耦**：便于单独测试和替换
6. **遵循六层架构**：修改在对应层级进行

### 禁止事项

- ❌ 使用未量化的 FP32 模型
- ❌ 引入大型依赖（如 PyTorch 完整版）
- ❌ 实时路径中使用 Python 列表推导式处理大数据
- ❌ 忽略内存泄漏风险
- ❌ 阻塞主线程的同步操作
- ❌ 硬编码魔法数字（使用配置文件）

---

## 📊 性能基准

| 场景     | MOTA | IDF1 | ID Switch | 延迟  |
| -------- | ---- | ---- | --------- | ----- |
| 单人场景 | ≥95% | ≥95% | <1%       | ≤30ms |
| 多人交叉 | ≥85% | ≥85% | <5%       | ≤40ms |
| 多人重叠 | ≥78% | ≥80% | <10%      | ≤50ms |

---

## 📂 数据结构定义

### Detection (检测结果)

```python
@dataclass
class Detection:
    """单次检测结果"""
    # 人体
    body_bbox: np.ndarray           # [x1, y1, x2, y2]
    body_crop: np.ndarray           # RGB image
    body_quality: float = 0.0
    body_embedding: Optional[np.ndarray] = None  # 256-d
    
    # 人脸 (可选)
    face_bbox: Optional[np.ndarray] = None
    face_crop: Optional[np.ndarray] = None
    face_quality: float = 0.0
    face_embedding: Optional[np.ndarray] = None  # 128-d
    
    # 传统特征
    color_feat: Optional[np.ndarray] = None      # 48-d
    lbp_feat: Optional[np.ndarray] = None        # 16-d
    geo_feat: Optional[np.ndarray] = None        # 8-d
    
    # 融合特征
    fused_feature: Optional[np.ndarray] = None
```

### Track (轨迹对象)

```python
@dataclass
class Track:
    """轨迹对象"""
    track_id: int
    state: TrackState = TrackState.TENTATIVE
    
    # 计数器
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    consecutive_hits: int = 1
    
    # 几何
    last_bbox: np.ndarray = None
    kalman: 'KalmanTracker' = None
    
    # 外观特征 (平滑后)
    face_feature: Optional[np.ndarray] = None
    body_feature: Optional[np.ndarray] = None
    
    # 特征库
    face_gallery: List[np.ndarray]  # max 8
    body_gallery: List[np.ndarray]  # max 15
```

### TrackState (状态枚举)

```python
class TrackState(Enum):
    TENTATIVE = 1   # 待确认
    CONFIRMED = 2   # 已确认
    LOST = 3        # 丢失
    DELETED = 4     # 已删除
```

---

## 📝 Git 提交规范

### Commit Message 格式

```
<type>(<scope>): <简短描述>

WHAT: 一句话描述动作与对象

WHY: 阐述业务目标、用户需求或缺陷背景

HOW: 概述实现策略、验证方式
```

### Type 类型

| Type     | 含义   | 使用场景                          |
| -------- | ------ | --------------------------------- |
| feat     | 新功能 | 新增功能特性                      |
| fix      | 修复   | Bug 修复                          |
| perf     | 性能   | 性能优化                          |
| refactor | 重构   | 代码重构（不新增功能、不修复Bug） |
| test     | 测试   | 添加或修改测试                    |
| docs     | 文档   | 文档变更                          |
| style    | 格式   | 代码格式调整（不影响逻辑）        |
| build    | 构建   | 构建系统或外部依赖变更            |
| ci       | CI/CD  | 持续集成配置变更                  |
| chore    | 杂务   | 其他不修改源码的变更              |

### Scope 范围

| Scope    | 说明         |
| -------- | ------------ |
| detector | 检测模块     |
| quality  | 质量评估模块 |
| feature  | 特征提取模块 |
| tracking | 轨迹管理模块 |
| fusion   | 特征融合模块 |
| config   | 配置相关     |
| deps     | 依赖管理     |

### 提交示例

```
feat(tracking): 实现三级级联匹配算法

WHAT: 为轨迹匹配模块添加三级级联匹配策略

WHY: 提高多目标跟踪的准确率，减少 ID Switch

HOW: Level1 高置信人脸匹配 → Level2 多特征联合匹配 → Level3 宽松匹配
```
