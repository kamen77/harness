# PRD: Pico 本地代码智能体 Harness

## 产品概述

Pico Harness 是面向代码仓库长链路任务开发的本地 Agent Harness，用于统一模型接入、工具调用、上下文管理、结构化记忆、运行审计与评测闭环，重点解决多轮任务中的上下文膨胀、重复读取、工具误调用和结果不可复现问题。

## 目标用户

- 本地使用 AI 完成代码仓库任务的开发者。
- 需要复盘工具调用链路、评估模型后端效果的工程团队。
- 希望在接入真实模型前先用可复现后端验证 Agent 流程的架构师。

## 功能清单

### P0

1. Agent Harness 架构
   - 支持统一模型后端接口、工具注册、会话状态、运行工作区和审计轨迹。
   - 验收标准：确定性 backend 可以驱动完整 agent loop，工具调用结果会进入下一轮模型上下文。

2. 工具调用治理
   - 提供 7 类标准工具：列目录、读文件、搜索文本、写文件、替换文本、运行 Python、写入记忆。
   - 验收标准：工具参数会被校验，路径必须限制在工作区内，高风险工具需要显式批准。

3. 上下文预算管理
   - 支持 prompt token 估算、上下文排序、预算裁剪、遗漏上下文摘要和 prompt cache。
   - 验收标准：超预算输入不会超过配置限制，被裁剪内容会生成摘要提示。

4. 结构化记忆
   - 支持 task、file、session 三类记忆记录，按相关度和新鲜度召回。
   - 验收标准：同一查询优先召回高相关且未过期的记录，文件变化后 freshness 校验可识别 stale。

5. 审计与评测
   - 支持 benchmark 执行和 pass_rate、attempts、tool_steps、failure category、trace 汇总。
   - 验收标准：内置 6 个标准化 benchmark 可本地运行并输出 JSON/文本结果。

### P1

1. GPT / Claude provider 对照
   - 支持 OpenAI-compatible 与 Anthropic-compatible HTTP provider。
   - 验收标准：缺少 API key 时给出明确错误，不影响本地 deterministic 测试。

2. 三类运行工作区
   - 支持 read_only、writable、ephemeral。
   - 验收标准：read_only 会拒绝写操作，ephemeral 可使用临时目录隔离副作用。

3. 敏感信息脱敏
   - 工具输出和审计记录中对常见 API key、Bearer token、密码字段脱敏。
   - 验收标准：测试覆盖典型 secret 格式。

### P2

1. 外部 benchmark 文件加载。
2. 更细粒度的成本统计。
3. 多模型批量对照报告。

## 用户流程

1. 开发者在本地仓库初始化 Pico Harness。
2. 通过 CLI 或 Python API 选择 backend 和工作区。
3. Agent 接收任务，拼装系统提示、记忆和用户输入。
4. 模型产生工具调用，Harness 执行参数校验、安全检查和工具分发。
5. 工具结果进入下一轮上下文，直到模型给出最终答复或达到预算限制。
6. 运行结束后输出结果、trace 和 benchmark 指标。

## 页面与接口结构

本项目提供本地 CLI、Python SDK 和 Web Console 三类使用入口。

- `py -m pico_harness run`：运行单次任务。
- `py -m pico_harness bench`：运行内置 benchmark。
- `py -m pico_harness memory add`：写入结构化记忆。
- `py -m pico_harness memory recall`：召回结构化记忆。
- `py -m pico_harness serve`：启动本地 Web Console。

## 非功能性需求

- 默认仅依赖 Python 标准库，降低本地运行门槛。
- 测试不依赖外部网络或真实 API key。
- 所有工具副作用默认受工作区和运行模式限制。
- 输出 trace 可序列化，便于后续审计与回归对比。
