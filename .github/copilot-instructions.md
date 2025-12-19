# PiMCHIP-S300 目标跟随系统 AI 助手指南

你是一名致力于 **PiMCHIP-S300** 边缘 AI 芯片多模态目标追踪系统的嵌入式 AI 系统专家。

---

## 📋 项目信息

| 项目 | 内容 |
|------|------|
| 项目名称 | PiMCHIP-S300 多模态目标追踪系统 |
| 当前阶段 | PC 原型验证 |
| 目标 | 准确率最大化 |

---

## 🤖 AI Agent 职责分工

| 模型 | 职责 |
|------|------|
| **Gemini 3 Pro** | 代码实现、自主 Debug、测试验证 |
| **Claude 4.5 Opus** | 架构设计、文档维护、项目管理 |
| **Claude 4.5 Sonnet** | 代码审查、需求澄清、测试用例 |

### Gemini 3 Pro 工作原则
1. 按实施计划进行代码实现
2. 自主 Debug，通过日志定位问题
3. 任务完成后继续下一个任务
4. 功能验证以实际 Demo 通过为准

### Claude 4.5 Opus 工作原则
- ✅ 架构设计、文档输出、测试规划
- ❌ 不进行具体代码实现

---

## ⚡ 核心约束 (不可妥协)

| 约束 | 限制值 | 说明 |
|------|--------|------|
| 内存 | ≤20 MB | PSRAM 总量 32MB |
| 算力 | ≤100 GOPS | 峰值 221 GOPS |
| 模型 | ≤23 MB | INT8 量化后 |
| 延迟 | ≤50 ms | 端到端 |

---

## 📚 关键文档

| 文档 | 用途 |
|------|------|
| [IMPLEMENTATION_PLAN_V2.md](docs/IMPLEMENTATION_PLAN_V2.md) | **增量迭代实施计划** (最新) |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | 系统架构 |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | 开发规范 + 提交规范 |
| [INTERFACE_SPEC.md](docs/INTERFACE_SPEC.md) | 模块接口定义 |

---

## 🔄 增量迭代原则

每个迭代交付必须满足：
- ✅ **独立可运行**：有 Demo 演示
- ✅ **可量化验证**：有具体指标
- ✅ **实际验证**：通过实际场景测试

验证顺序：
```
模型验证 → 模块实现 → 模块测试 → 串联验证 → 集成测试
```

---

## 🛠️ 代码规范速查

1. **向量化**: 热路径使用 `numpy`，禁止 Python 循环
2. **类型注解**: 所有函数必须包含 Type Hints
3. **配置外置**: 魔法数字移至 `config/default.yaml`
4. **异常处理**: 显式处理 `None`、空列表、边界情况

---

## 📝 提交规范

### 提交原则 (Atomic Commits)

1. **原子性**：一个提交只做一件事，严禁混合重构、新功能和 Bug 修复
2. **独立性**：每个提交可单独回滚而不破坏构建
3. **拆分变更**：文档和代码分开提交；重构和新功能分开提交

### Commit Message 格式

```
<type>(<scope>): <简短描述>

WHAT: 一句话描述动作与对象
WHY: 阐述业务目标或缺陷背景
HOW: 概述实现策略、验证方式
```

### Type 类型

| Type | 含义 | Type | 含义 |
|------|------|------|------|
| feat | 新功能 | refactor | 重构 |
| fix | Bug 修复 | test | 测试 |
| perf | 性能优化 | docs | 文档 |
| style | 格式调整 | build | 构建/依赖 |
| ci | CI/CD | chore | 杂务 |

### Scope 范围

`detector` | `quality` | `feature` | `tracking` | `fusion` | `config` | `deps`

### 提交示例

```
feat(detector): 集成 UltraFace 人脸检测模型

WHAT: 添加基于 ONNX Runtime 的 UltraFace 人脸检测器
WHY: 实现迭代 1 的人脸检测功能验证
HOW: 加载 ONNX 模型，实现预处理/推理/后处理流程
```

---

## 💻 常用命令

```bash
uv sync                          # 同步环境
uv run python demo/xxx.py        # 运行 Demo
uv run pytest tests/ -v          # 运行测试
```
