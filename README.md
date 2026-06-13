# PharmAssist · 医药知识智能助手

面向医学科学联络官（MSL）的统一问答入口。系统按问题复杂度自动路由：**简单问题走 RAG 秒回**，**复杂问题走 Research Agent 多步检索**——两条路径共享一套流式事件接口与一套引用展示。

> 这是一个 demo 项目。重点不是"什么都用 LLM"，而是想清楚**哪些环节根本不需要 LLM**——这才是这套架构最想表达的东西。

---

## 1. 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key（在项目根新建 .env）
echo "OPENAI_KEY=sk-..." > .env
echo "HF_TOKEN=hf_..." >> .env   # 仅用于首次下载 bge-small embedding

# 3. 启动 Gradio UI
python app.py
# → 访问 http://127.0.0.1:7860
```

首次启动会自动构建向量索引（~30 秒），落盘到 `storage/`。之后每次启动都是冷启动 + 索引加载（~3 秒）。

数据集：4 份 FDA 批准的药品说明书 XML（Clopidogrel / Lisinopril / Metformin / Atorvastatin），已预解析为 JSON，置于 `data/drug_labels/`。

---

## 2. 系统架构

```mermaid
flowchart TD
    Q[用户提问] --> R{Query Router<br/>检索打分 top_k_avg}
    R -- "avg ≥ 0.79<br/>简单问题" --> RAG[RAG Engine<br/>LlamaIndex 检索 + LLM 生成]
    R -- "avg &lt; 0.79<br/>复杂问题" --> AG[Research Agent<br/>LangGraph ReAct]

    RAG --> CHK{答案是否<br/>信息不足?}
    CHK -- 否 --> OUT[结构化答案 + 引用]
    CHK -- 是<br/>软兜底 --> AG

    AG --> OUT

    style R fill:#fff4d6,stroke:#d4a017
    style CHK fill:#ffe8cc,stroke:#c97a1d
    style RAG fill:#d4f0d4,stroke:#2e8b57
    style AG fill:#d6e8ff,stroke:#3a6db5
```

**两段式分流**——第一道阀门（检索分数）抓住绝大多数问题，第二道阀门（RAG 自报"我不知道"）救回检索没拦住的漏网之鱼。两道阀门**用了不同的判据**：检索分数衡量"问题在文档里有没有匹配段落"，RAG 答案语义衡量"匹配到的段落能不能回答问题"。这是路由设计里最关键的一条洞察。

测试集表现：20 道路由测试题（10 简单 + 10 复杂），硬阈值阶段 17/20 命中，软兜底救回剩余 3 道，**端到端准确率 20/20**。

---

## 3. 核心架构决策（ADR）

### ADR-1：硬阈值 + 软兜底，不用 LLM 路由

**背景**：路由判断要回答的问题是"这条 query 是不是简单问题"。

**候选方案**：
- (A) LLM 判断器——精度高但每次查询多 ~1 秒延迟与一份 token 成本
- (B) 启发式关键词规则——0 成本但同义词/假名容易绕过（compare = versus = differences）
- (C) 直接用 retriever 的检索分数作判据——0 额外成本（检索本来就要做）

**选择**：(C) `top_k_avg` 分数阈值 + 关键词软兜底。

**关键洞察**：
- 用 `top_k_avg` 而非 `max`——简单问题的特征是"多条都高分"（答案集中），复杂问题是"只有一条勉强相关"（答案零散）。avg 把这种**集中度**编码进了一个数字。
- 阈值 `0.79` 由 `scripts/calibrate_router.py` 在 simple/complex 各 10 题的标注集上扫描得出。
- 阈值方案天花板是 17/20——剩下 3 道是检索分高但答不出来的"骗子题"（关键词在 label 里、但问的是 label 之外的对比/最新指南）。这部分由软兜底接手：RAG 输出含 `"don't know"` / `"beyond the drug label"` 等约定句式时，自动升格到 Agent。

**权衡接受**：硬阈值会有假阴性（简单问题被误送到 Agent，多花几秒），软兜底只覆盖假阴性方向。**这是有意为之**——假阴性最多浪费时间，假阳性会让用户拿到"假装回答了的错答案"，后者代价高得多。

---

### ADR-2：LlamaIndex + LangGraph 双框架

**背景**：RAG 层和 Agent 层职责完全不同——RAG 要的是索引/检索/向量库的开箱即用；Agent 要的是状态管理、条件分支、ReAct 循环。

**候选方案**：
- (A) 全 LangChain/LangGraph——Agent 强但 RAG 链路冗长
- (B) 全 LlamaIndex——RAG 强但 Agent 抽象较薄
- (C) 双框架，按职责拆分

**选择**：(C)。RAG 层用 LlamaIndex（`SentenceWindowNodeParser` + `VectorStoreIndex` + `MetadataReplacementPostProcessor`），Agent 层用 LangGraph（`StateGraph` + `bind_tools`）。

**权衡**：
- 代价：两套依赖、两套抽象习惯，新人上手成本略高。
- 收益：每一层都用了它们最擅长做的事——LlamaIndex 的窗口式分块对药品说明书这种长 section 文本召回率显著优于固定 chunk；LangGraph 的 `state + conditional_edges` 让"到 max_iter 切换 prompt 强制收尾"这种逻辑写起来非常自然。
- 关键边界：两个框架**互不持有对方对象**。RAG engine 通过 `set_rag_engine()` 注入到 `lookup_drug_label` tool，Agent 内部完全不感知 LlamaIndex 的存在。这条边界让 Agent 可以独立测试。

---

### ADR-3：识别并防御三个系统边界

测试中发现三类**真实存在但容易被忽视**的失败模式。每一个都通过显式设计而非"再调一次 LLM"来解决——因为它们是系统边界，不是 bug。

**边界 1：嵌入模型的语言假设**
- `bge-small-en-v1.5` 是英文嵌入。中文 query "氯吡格雷有什么禁忌？"会让 top_k_avg 坍缩到 ~0.4，全部走 Agent。
- 处理：作为已知边界文档化。生产场景应换 `bge-m3` 或多语言模型；但 demo 数据本身是英文 label，此时英文嵌入是更优解。

**边界 2：阈值的离散性**
- 同一问题的英文版能命中阈值，中文版可能落在阈值另一边——单点阈值是离散的、对扰动敏感。
- 处理：软兜底承担了"阈值附近的连续过渡"角色——硬阈值给一个粗判断，软兜底用语义信号纠偏。

**边界 3：Agent 在零证据下的幻觉风险（最关键）**
- 早期版本中，问"厦门天气怎么样？"——`search_pubmed` 返回空，Agent 居然用自己的预训练知识编出了一段完整气候描述。
- 根因：原 prompt 只规定了"有证据怎么写"，没规定"无证据时拒绝"。
- 修复：在 NORMAL_PROMPT 与 FINAL_SYNTHESIS_PROMPT 中显式添加 **No-evidence policy**——空结果/占位符/错误一律视为"无可用证据"，**只能用一句固定拒答**。
- 同时加入"穷尽相关工具再拒答"的反补丁，避免修过头变成什么都拒答（C8 回归测试用例）。
- 修完跑了 4 道回归用例：天气问题 ✅ 拒答；C3/C4 ✅ 正常合成；C8 ✅ 用部分可用证据 + 显式承认缺口。

---

## 4. Research Agent 内部

```mermaid
stateDiagram-v2
    [*] --> llm

    llm --> action: tool_calls 非空
    llm --> [*]: tool_calls 为空<br/>（已合成最终答案）

    action --> llm: 工具结果回写<br/>messages + evidence

    note right of llm
        每轮 iter +1
        若 iter ≥ max_iterations
        切到 FINAL_SYNTHESIS_PROMPT
        且不绑定工具，强制合成
    end note
```

**ReAct 循环**：LLM 推理 → 决定调用哪个工具 → 工具执行 → 结果回写到对话历史 → 下一轮 LLM 推理。

**两个状态通道**（关键设计）：
- `messages`：进入 LLM 注意力，承载思考-行动循环
- `evidence`：系统级旁路，记录每次工具调用的完整结果，只供前端引用展示与审计——**不污染 LLM 注意力**

**强制收尾**：到达 `max_iterations`（默认 5）时，自动切换到 `FINAL_SYNTHESIS_PROMPT` 且**不再绑定工具**——即使 LLM 还想调用，也只能基于已有证据合成答案。这避免了死循环。

**5 个工具**：
- `lookup_drug_label`——本地 RAG 检索（快、可靠）
- `search_pubmed`——真 PubMed E-utilities API
- `get_drug_interactions`——真药物相互作用数据
- `get_fda_alerts` / `get_treatment_guidelines`——占位实现，签名就位

---

## 5. 项目结构

```
demo/
├── app.py                       # Gradio 入口：双栏布局 + 流式事件渲染
├── routers/
│   └── query_router.py          # 硬阈值 + 软兜底，对外暴露 RouterEngine
├── engines/
│   ├── rag_engine.py            # LlamaIndex 检索 + OpenAI 生成
│   └── research_agent.py        # LangGraph ReAct，query_stream 为单一真源
├── tools/
│   ├── pubmed_tool.py           # PubMed E-utilities 真实查询
│   ├── drug_label_tool.py       # 复用 RAG engine 的本地检索
│   ├── drug_interactions_tool.py
│   ├── fda_alerts_tool.py       # 占位
│   └── guidelines_tool.py       # 占位
├── data/
│   ├── loader.py                # JSON → LlamaIndex Document 转换器
│   ├── drug_labels/*.json       # 4 份解析好的 FDA label
│   └── xml/                     # 原始 XML（DailyMed 格式）
├── scripts/
│   ├── xml_parser.py            # XML → JSON
│   ├── calibrate_router.py      # 阈值校准
│   └── test_*.py                # 各层端到端测试
├── tests/
│   └── router_test_questions.json  # 路由标注集（10 simple + 10 complex）
└── storage/                     # LlamaIndex 索引持久化（首次启动生成）
```

**入口收敛**：所有外部消费者只通过 `RouterEngine.query_stream(question)` 进入系统——这是**唯一的对外接口**。`query()` 是消费 `query_stream` 合成的 4 行包装器，保持向后兼容。

**事件类型**：`router` / `rag_done` / `fallback` / `thinking` / `tool_call` / `tool_result` / `final`——每一种都是结构化字典，前端按 type 分发渲染。这避免了"字符串流 + 正则解析"的脆弱前后端契约。

---

## 6. 已知边界

- **数据规模**：仅 4 份 label。生产环境需考虑大规模索引下的检索延迟、索引更新、元数据管理。
- **嵌入语言**：英文嵌入 + 英文 label。中文提问会导致检索分数坍缩——这是嵌入模型而非系统的边界。
- **占位工具**：`get_fda_alerts` / `get_treatment_guidelines` 是签名占位。生产环境应对接 OpenFDA / MedWatch / UpToDate / NCCN 等。
- **路由阈值**：`0.79` 是当前 4 份 label 上校准的结果。换数据集后需要重新跑 `scripts/calibrate_router.py`。
- **零证据策略**：通过 prompt engineering 实现，**不是数学保证**。极端 prompt 攻击下仍有可能绕过——生产场景需在 prompt 之外再加一层确定性的 evidence 检查（例如：evidence 池为空 → 强制返回拒答模板）。

---

## 7. 测试与验证

```bash
# 各层独立测试（按从下到上顺序）
python scripts/test_rag.py          # RAG 引擎冒烟测试
python scripts/test_router.py       # 20 题路由准确率
python scripts/test_fallback.py     # 软兜底链路
python scripts/test_agent.py        # Agent 多步推理

# 阈值重新校准
python scripts/calibrate_router.py
```

UI 自带 5 道示例问题——前 2 道走 RAG，后 3 道走 Agent，覆盖三条路径（rag / rag→agent 软兜底 / agent 直走）。

---

## 8. 数据与评审

仓库为公开演示版本，仅包含 4 份 FDA label 中的 2 份（Clopidogrel + Lisinopril）作为示例。完整数据集（4 药 + 原始 XML）与可复现的运行环境如评审需要，请通过简历上的联系方式与作者获取。

本项目以 [MIT License](LICENSE) 开源——评审、学习、二次开发均可，仅需保留版权声明。
