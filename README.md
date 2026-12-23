# InsurMate-AGENT

InsurMate-AGENT（灵犀智能客服）是一个基于多 Agent 协作架构的智能预约与咨询系统。项目基于 FastAPI、LangChain 1.x（LangGraph）、FAISS、SQLite 和多 Agent 协作架构，实现了意图识别与任务路由、RAG 知识问答（支持 Prism RAG MCP 接入）、咨询域有界 ReAct 工具循环、顾问智能匹配与预约管理（确认节点原生 function calling）、客户行为分析、分层记忆系统、运行时 Skill 机制、跨域只读子 Agent 编排与 Agent 评估体系等能力。

这个项目的核心目标不是只做一个普通的预约表单，而是尝试把智能客服日常需要处理的高频工作自动化：理解用户想咨询还是预约，判断服务偏好，匹配顾问，检查可用时间，生成预约结果，并在必要时结合天气、历史行为和偏好数据给出更贴近用户的提醒与推荐。

## 项目背景

本项目尝试用 AI Agent 的方式重构保险顾问预约与咨询流程。让系统能够像一个智能客服一样主动理解用户需求，并把不同任务分发给对应的专业 Agent 处理。它既适用于保险行业，也可以扩展到其他需要人员排班、预约调度和智能客服的服务行业。

## 核心能力

- **智能任务分类**：自动识别用户是在咨询服务、预约顾问、查询无关问题，还是触发顾问工作上报/复合任务，并将请求路由到对应 Agent（appointment / query / composite / statistics / other）。
- **多 Agent 协作**：通过任务分类 Agent、咨询 Agent、预约 Agent 和用户行为 Agent 分工处理复杂流程，减少单个模块的职责膨胀。
- **咨询域有界 ReAct 工具循环**：咨询机器人通过原生 function calling 绑定三个只读工具（知识检索 / 顾问资料 / 顾问档期），工具结果以 tool 消息回灌后进行有限轮规划（默认最多 3 步），带单工具调用预算、Pydantic 参数校验、重复调用去重与失败回退基线检索；由运行时开关 `consultation_react_enabled` 控制（默认开启）。
- **预约确认节点五意图分发**：等待确认时模型输出五个 intent 之一（confirm_weather / query_prism / update_slots / continue_ask / task_classification），并按 intent 以原生 `tool_calls` 调用 `get_current_weather` / `prism_search`；Host 侧按工具注册表精确路由，做 Pydantic 参数校验，并防御性丢弃不期望的工具调用。
- **RAG 知识咨询**：优先通过 Prism RAG（MCP）检索，不可用时降级本地 FAISS 向量索引 / 关键词匹配，结合大模型生成自然语言回答，支持流式输出。
- **智能预约管理**：根据用户需求、顾问专长、历史偏好和可用时间进行匹配，辅助完成预约确认；顾问名模糊校验、推荐替代顾问、冲突检测与二次确认形成完整闭环。
- **用户行为分析**：记录用户交互与预约行为，分析偏好模式，并用于后续推荐和个性化反馈。
- **个性化提醒**：在预约完成后，可结合实时天气等外部信息生成更贴近实际场景的提醒。
- **Embedding 缓存优化**：通过数据库缓存、进程内缓存与文件缓存减少重复向量计算，提高知识检索性能。
- **数据管理能力**：支持知识库、顾问信息和用户行为数据的增删改查，并在数据变化后自动维护索引。
- **日志与兜底机制**：保留关键处理过程日志，在信息不足或异常情况下提供更稳定的降级处理。
- **记忆系统（全链路接通）**：对话账本（Transcript）每轮落库并**注入 LLM prompt**；长期记忆按 user/feedback/project/reference 四类自动提取；每次调用前组装「历史摘要 + 最近对话 + 长期记忆」三段式上下文；四层压缩（超长消息截断并保留原文 → 时间驱动清理 → 异步折叠局部片段 → LLM 摘要兜底 + 熔断）。可在 `/memory` 页面查看记忆与注入预览。
- **运行时 Skill 机制**：`skills/` 目录定义业务技能（知识咨询/天气提醒/客户回访），SkillManager 按 frontmatter 渐进式匹配与加载，把行为规范从硬编码 prompt 解耦为可独立迭代的能力包。
- **跨域任务编排（4 个只读 WorkerSubAgent）**：主调度器识别「同时问知识 + 要预约」的复合任务后，并行查询知识/顾问/记忆/历史四个只读子 Agent，合并结果后由主链路输出「知识答案 + 顾问建议 + 是否预约」。子 Agent 不持状态、不写库，可通过运行时配置（`/api/system/rag-config` 的 `composite_workers`）逐个开关（支持消融实验）。
- **Agent 评估体系（EDD）**：六套件评估（意图/抽取/RAG/端到端/交接/消融）+ 咨询 A/B 对比 + 业务×信息完整度矩阵 + 发布闸门（`eval/release_gate.py`，均值口径、缺报告即失败），评估驱动开发，每次改动跑回归。
- **Prism RAG MCP 接入**：通过 MCP 协议调用 Prism 独立 RAG 服务（混合检索+重排），不可用时自动降级本地 FAISS / 关键词匹配。

## 系统架构

项目采用严格的五层架构，核心原则是：**下层不能反向调用上层**。这样可以避免循环依赖，让业务逻辑、数据访问和接口编排保持清晰边界。

```text
Web & Application Layer
    ↓  app.py, web/：页面、路由入口、系统启动
API Layer
    ↓  api/：外部接口、请求编排、响应封装
Agents Layer
    ↓  agents/：AI Agent、任务路由、对话流程控制
Services Layer
    ↓  services/：业务逻辑、推荐算法、向量处理
DB Layer
    ↓  db/：数据模型、数据库连接、Repository
```

### 允许的调用方向

- Web 层调用 API 层
- API 层调用 Agents 层或 Services 层
- Agents 层调用 Services 层
- Services 层调用 DB 层

### 禁止的调用方式

- 下层反向调用上层
- Web 层绕过 API 直接访问 Services 或 DB
- Agents 层绕过 Services 直接访问 DB
- Services 层调用 Agents、API 或 Web

## Agent 设计

### Task Classification Agent

任务分类 Agent 是系统的主调度器，负责分析用户输入、判断任务类型，并把请求分发给合适的专业 Agent。

```text
用户输入 → 意图分析 → Agent 路由 → 响应协调
```

主要职责：

- 判断用户意图
- 维护对话状态
- 控制不同 Agent 之间的切换
- 处理无法分类或超出能力范围的问题

### Consultation Agent

咨询 Agent 负责知识问答场景，通过有界 ReAct 工具循环取证，再结合大模型生成回答。

```text
任务分类 → 规划器（原生 function calling 选工具）→ 执行只读工具 → ToolMessage 回灌 → （≤3 步）→ 检索来源透出 → 流式回答
```

主要职责：

- 区分咨询问题类型（前置门控，非咨询类回流归类）
- 规划器调用三个只读工具：`knowledge_search`（Prism RAG MCP 优先，三级降级）、`advisor_profile`（顾问资料）、`advisor_schedule`（顾问档期）
- 对工具调用做白名单、Pydantic 参数校验、重复调用去重与单工具调用预算；失败或无证据时回退基线检索
- 命中业务 **Skill**（knowledge-consult）时注入技能指引
- 构建提示词、生成自然语言回答

### Appointment Agent

预约 Agent 负责预约相关流程，包括解析用户输入、匹配顾问、检查预约信息、生成确认消息等。

```text
任务分类 → 槽位抽取（JSON）→ 顾问匹配 / 冲突检测 → 二次确认（五意图 + 原生 function calling）→ 预约落库 → 天气提示
```

主要职责：

- 提取预约时间、服务项目、顾问偏好等信息（槽位抽取 + 跨轮历史回填）
- 匹配合适顾问：姓名模糊校验（不存在的名字不写入槽位并请用户确认）、冲突检测、推荐替代顾问
- 处理信息缺失时的追问与改期
- 确认等待节点按五意图分发（confirm_weather / query_prism / update_slots / continue_ask / task_classification），按需调用 `get_current_weather` / `prism_search`
- 生成预约结果和提醒

### User Behavior Agent

用户行为 Agent 更偏向后台智能分析，不完全依赖用户显式请求。它会根据交互记录、预约历史和偏好数据分析用户行为，为后续推荐提供依据。

```text
行为记录 → 模式分析 → 偏好更新 → 个性化推荐
```

主要职责：

- 记录用户行为
- 分析偏好模式
- 生成推荐依据
- 支持主动反馈和个性化服务

## 核心设计思想

### 1. 用任务分类降低系统复杂度

系统并不让一个 Agent 处理所有事情，而是先判断用户意图，再分发给对应模块。这样可以让咨询、预约、行为分析等逻辑保持独立，也更容易扩展新的 Agent。

### 2. 用 RAG 解决专业知识回答

保险产品相关的项目介绍、注意事项、适用人群等内容更适合通过知识库维护。RAG 能让回答基于可控知识来源，而不是完全依赖大模型自由生成。

### 3. 用用户行为让推荐更个性化

系统会记录用户的咨询、预约和偏好信息。后续在推荐顾问或服务项目时，可以结合历史行为，而不是每次都从零开始询问。

### 4. 用分层架构保证可维护性

Agent 负责智能流程，Service 负责业务逻辑，Repository 负责数据访问。每层只关心自己的职责，减少后期修改时的连锁影响。

### 5. 为真实业务场景预留扩展空间

项目目前以本地 SQLite 和单体服务为主，但架构上预留了模型提供商切换、MCP 外部服务接入、后台任务、缓存优化和云端部署的扩展方向。

## 技术栈

- **后端框架**：FastAPI、Uvicorn
- **AI 框架**：LangChain 1.x（LangGraph `create_agent`，取代旧版 AgentExecutor）
- **大模型接入**：兼容 OpenAI 格式的模型提供商，例如 Qwen、DeepSeek（`deepseek-flash`）、Zhipu、OpenAI、Azure OpenAI
- **向量检索**：FAISS（本地知识库）+ Prism RAG（外部混合检索）
- **数据库**：SQLite、SQLAlchemy（含对话账本、长期记忆表）
- **RAG 能力**：Embedding（智谱 Embedding-3）、向量索引、MCP 检索、提示词构建
- **流式响应**：Python AsyncGenerator
- **前端页面**：Jinja2 模板、共享设计系统（`web/static/styles.css`，左侧边栏 + 深色墨蓝玻璃风格）
- **外部服务扩展**：MCP（Prism RAG 知识检索 / OpenWeather 天气）
- **记忆系统**：对话账本（Transcript）+ 长期记忆（四类）+ 四层压缩
- **工具调用**：原生 function calling（`bind_tools` + `AIMessage.tool_calls`）+ 工具注册表 + Pydantic 参数校验
- **Skill 机制**：运行时业务技能（`skills/` + SkillManager 渐进式披露）
- **评估体系**：六套件评估脚本 + 咨询 A/B 对比 + 业务×完整度矩阵 + 发布闸门（EDD）
- **配置管理**：python-dotenv
- **后台任务**：schedule

## 项目结构

```text
InsurMate-AGENT/
├── agents/                         # 多 Agent 智能层
│   ├── task_classification_agent.py # 任务分类与主路由
│   ├── consultant_agent.py          # RAG 咨询 Agent
│   ├── appointment_agent.py         # 智能预约 Agent
│   ├── user_behavior_agent.py       # 用户行为分析 Agent
│   ├── skill_manager.py             # 运行时 Skill 管理器（渐进式披露）
│   ├── composite/                   # 跨域只读并行编排
│   │   ├── orchestrator.py          # 编排器（asyncio.gather 并行 + 单点失败隔离）
│   │   └── workers/                 # 4 个只读子 Agent（知识/顾问/记忆/历史）
│   ├── task_classification/         # 意图识别、状态管理、路由逻辑
│   ├── consultant/                  # 知识检索、提示词、回答生成
│   │   ├── mcp_client.py            # Prism RAG MCP 客户端（stdio）
│   │   ├── knowledge_retriever.py   # 三级降级检索（Prism→FAISS→关键词）
│   │   ├── consultation_react.py    # 咨询域有界 ReAct 循环（规划/回灌/预算/回退）
│   │   └── consultation_tools.py    # 三个只读工具（知识/顾问资料/顾问档期）
│   ├── appointment/                 # 预约解析、顾问匹配、消息构建
│   │   ├── input_parser.py          # 两套 System Prompt + 原生 function calling
│   │   └── tool_registry.py         # 工具注册表 + PrismSearchTool（Pydantic schema）
│   └── user_behavior/               # 行为记录、偏好管理、模式分析
├── api/                             # API 编排层
│   ├── appointment.py               # 预约接口
│   ├── consultation.py              # 咨询接口
│   ├── task.py                      # 任务分类接口
│   ├── chat_handler.py              # 流式聊天处理（记忆账本接入）
│   ├── technician.py                # 顾问管理接口
│   ├── knowledge.py                 # 知识库管理接口
│   ├── system_status.py             # 系统状态接口（模型/检索来源/跨域开关）
│   ├── memory.py                    # 记忆管理接口（含 context-preview）
│   ├── eval_api.py                  # 评测看板接口（趋势/闸门/消融）
│   └── user_behavior_analysis.py    # 用户行为分析接口
├── services/                        # 业务逻辑层
│   ├── appointment_service.py       # 预约业务逻辑
│   ├── knowledge_service.py         # 知识库管理（向量/关键词降级）
│   ├── memory_service.py            # 记忆服务（账本+长期记忆+四层压缩）
│   ├── recommendation_service.py    # 推荐逻辑
│   ├── technician_service.py        # 顾问信息管理
│   ├── text_embedding.py            # Embedding 与向量处理（含降级匹配）
│   └── user_behavior_service.py     # 用户行为服务
├── db/                              # 数据持久化层
│   ├── models.py                    # SQLAlchemy 模型（含对话账本/长期记忆表）
│   ├── db_router.py                 # 数据库路由
│   ├── local_db.py                  # 本地数据库操作
│   ├── base/                        # 数据库基础接口
│   └── repositories/                # Repository 数据访问封装（含 conversation/memory）
├── skills/                          # 运行时业务技能（SKILL.md + frontmatter）
│   ├── knowledge-consult/           # 知识咨询技能
│   ├── weather-reminder/            # 天气提醒技能
│   └── followup-recall/             # 客户回访技能
├── evalsets/                        # 评测集（意图/抽取/RAG/端到端/复合/咨询/矩阵）
├── eval/                            # 评估体系（组件/端到端/多Agent/对比/矩阵/发布闸门）
├── eval_reports/                    # 评估报告输出
├── config/                          # 配置模块
│   ├── constants.py                 # 常量与枚举（确认节点五意图及其工具映射）
│   ├── intent_lexicon.py            # 跨域意图词典（单一来源）
│   ├── runtime_config.py            # 运行时配置（检索策略/跨域开关/ReAct 开关）
│   ├── database.py                  # 数据库配置
│   ├── model_provider.py            # 模型与 Embedding Provider 工厂
│   ├── settings.py                  # 应用配置
│   └── time_config.py               # 时间与排班配置
├── web/                             # Web 页面层
│   ├── routes.py                    # 页面路由（含 /chat/reset）
│   ├── templates/                   # HTML 模板（共享侧栏 _sidebar.html）
│   └── static/                      # 静态资源（styles.css 设计系统）
├── data/                            # 数据库与缓存目录
├── tests/                           # 测试用例（unit/integration/live 分层）
├── conftest.py                      # pytest 隔离配置
├── pyproject.toml                   # 项目配置 + pytest markers
├── app.py                           # 应用入口
├── requirements.txt                 # Python 依赖
├── .env.example                     # 环境变量模板
└── README.md                        # 项目说明
```

## 快速开始

### 1. 创建虚拟环境

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows CMD：

```cmd
.venv\Scripts\activate.bat
```

macOS 或 Linux：

```bash
source .venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制环境变量模板：

```bash
cp .env.example .env
```

Windows PowerShell 可以使用：

```powershell
Copy-Item .env.example .env
```

然后在 `.env` 中填写模型和数据库配置。项目支持 OpenAI 兼容格式的大模型与 Embedding 服务。

```env
# ===== 对话模型（DeepSeek）=====
MODEL_PROVIDER=openai-compatible
LLM_API_KEY=your_deepseek_api_key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-flash

# ===== Embedding（智谱，DeepSeek 不提供通用 embedding）=====
EMBEDDING_PROVIDER=openai-compatible
EMBEDDING_API_KEY=your_zhipu_api_key
EMBEDDING_BASE_URL=https://open.bigmodel.cn/api/paas/v4
EMBEDDING_MODEL=Embedding-3

# ===== Prism RAG（MCP 接入，可选；不可用时自动降级本地 FAISS）=====
PRISM_ENABLED=true
PRISM_BASE_URL=http://127.0.0.1:5001
PRISM_USERNAME=admin
PRISM_PASSWORD=your_prism_admin_password
PRISM_MCP_SCRIPT=E:/Projects/Prism/Prism/mcp_server/prism_mcp_server.py

# ===== 天气（预约成功提示用，可选）=====
OPENWEATHER_API_KEY=your_openweather_api_key_here

# ===== 可选：DeepSeek 思考模式（默认关闭，开启提升推理但增加延迟）=====
# LLM_THINKING_ENABLED=true
# LLM_REASONING_EFFORT=high

DATABASE_URL=sqlite:///./data/insurmate.db

DEBUG=True
LOG_LEVEL=INFO
```

常见配置方向：

- Qwen：使用阿里云百炼或 DashScope 的模型、Base URL 和 API Key。
- DeepSeek：可用于聊天模型，Embedding 可搭配其他兼容服务。
- Zhipu：可配置智谱的聊天模型和向量模型。
- Azure OpenAI：将 `MODEL_PROVIDER` 设置为 `azure`，并补充对应的 Azure OpenAI 环境变量。

### 4. 启动服务

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8001 --reload
```

启动后可以访问：

- Web 页面：http://127.0.0.1:8001
- API 文档：http://127.0.0.1:8001/docs
- ReDoc 文档：http://127.0.0.1:8001/redoc

## 测试

运行全部测试：

```bash
pytest
```

运行单个测试文件：

```bash
pytest tests/test_task_classification_agent.py
```

测试分层（pyproject.toml markers）：

```bash
pytest -m unit          # 纯单元测试（不依赖 LLM）
pytest -m integration   # 集成测试（真实 LLM）
pytest -m "not live"    # 默认快速回归
```

## 评估体系（EDD）

项目采用**评估驱动开发**：先定义成功标准（评测集 + 阈值），再实现功能；每次改动跑评估回归，发布闸门不达标即阻塞。

评估覆盖六个套件：意图分类、预约抽取、RAG 检索、端到端多轮、多 Agent 交接、跨域消融；另有两组扩展评测：咨询 A/B 对比（基线 workflow vs 有界 ReAct，`evalsets/consultation.jsonl`）与业务 × 信息完整度正交矩阵（`evalsets/e2e_matrix.jsonl`）。每个用例都带 `failure_type`，失败可归因到具体组件；报告自动记录 `run_id` / `git_sha` / 模型 / 检索配置，保证可追溯。

```bash
# 组件级评估（意图分类 / 预约抽取 / RAG 检索）
python eval/run_component_eval.py

# 端到端多轮评估（先启动服务：uvicorn app:app --port 8765）
python eval/run_e2e_eval.py --base-url http://127.0.0.1:8765

# 多 Agent 协作评估（交接轨迹 + 消融）
python eval/run_multi_agent_eval.py --base-url http://127.0.0.1:8765

# 咨询域 A/B 对比（开关切换 off/on）
python eval/run_consultation_compare.py --base-url http://127.0.0.1:8765

# 业务 × 信息完整度正交矩阵（22 条端到端场景）
python eval/run_matrix_e2e.py --base-url http://127.0.0.1:8765

# 发布闸门（读取最新报告，按阈值判定能否上线）
python eval/release_gate.py
```

评测集位于 `evalsets/*.jsonl`，运行结果写入 `eval_reports/`（不入库）。在线可用 `/eval` 页面查看闸门状态、趋势与失败明细。

## Harness 工程

本项目采用 **Harness（编排工程）** 方法论开发：围绕"指令 / 工具 / 验证 / 反馈"四层外壳组织实现，使 Agent 行为可约束、可验证、可迭代。

- 指令壳：`skills/*/SKILL.md` + 提示词（渐进式披露）
- 工具壳：Prism MCP + 本地工具 + 三级降级
- 验证壳：六套件评估 + 发布闸门 + 测试分层
- 反馈壳：对话账本 + 长期记忆 + 四层压缩

## 主要页面

全部页面共用左侧边栏 App 壳与 `web/static/styles.css` 设计系统：

- 首页聊天与预约入口：`web/templates/index.html`（对话流 / 快捷问题 / 检索设置弹层）
- 知识库管理：`web/templates/knowledge_management.html`
- 顾问管理：`web/templates/technician.html`
- 顾问排班：`web/templates/technician_schedule.html`
- 用户行为分析：`web/templates/user_behavior_analysis.html`
- 记忆管理：`web/templates/memory_management.html`（账本 / 长期记忆 / 注入预览）
- 评测看板：`web/templates/eval_dashboard.html`（闸门 / 趋势 / 消融 / 明细）

## 项目价值

这个项目把多 Agent、RAG、用户行为分析、预约调度和外部工具接入放在同一个真实业务场景中验证。它既是一个保险智能客服系统原型，也是一套面向真实对话场景的 Agent 工程化实现：意图路由、工具调用、记忆注入、跨域编排与评估闭环都有可运行的落地。
