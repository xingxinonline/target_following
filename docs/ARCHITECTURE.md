# 系统架构文档

本文档详细描述了 PiMCHIP-S300 多模态目标追踪系统的架构设计、核心算法参数及数据结构。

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
