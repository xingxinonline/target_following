# 开发指南

本文档包含 PiMCHIP-S300 多模态目标追踪系统的开发规范、测试要求、依赖管理及常见问题解答。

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

### 提交原则 (Atomic Commits)

1.  **原子性**：一个提交只做一件事。严禁将重构、新功能和 Bug 修复混合在同一个提交中。
2.  **独立性**：每个提交都应该是完整的，可以单独回滚而不破坏构建。
3.  **拆分变更**：
    *   如果同时修改了文档和代码，请分开提交。
    *   如果重构了代码并添加了新功能，请先提交重构，再提交新功能。
    *   大型功能应拆分为多个小的逻辑提交（如：先定义接口，再实现逻辑，最后添加测试）。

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

---

## 📊 性能基准

| 场景     | MOTA | IDF1 | ID Switch | 延迟  |
| -------- | ---- | ---- | --------- | ----- |
| 单人场景 | ≥95% | ≥95% | <1%       | ≤30ms |
| 多人交叉 | ≥85% | ≥85% | <5%       | ≤40ms |
| 多人重叠 | ≥78% | ≥80% | <10%      | ≤50ms |
