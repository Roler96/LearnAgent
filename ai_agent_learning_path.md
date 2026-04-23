# AI Agent 开发学习路线与评估体系

> 基于 2026 年各大厂招聘要求整理，从零基础到生产级 Agent 开发的完整路径

---

## 🗺️ 总览

```
阶段一：基础认知 (1-2周)
  ↓
阶段二：Prompt Engineering 与推理 (1-2周)
  ↓
阶段三：RAG 架构 (2-3周)
  ↓
阶段四：工具调用与 Function Calling (2周)
  ↓
阶段五：Agent 范式与编排 (2-3周)
  ↓
阶段六：Multi-Agent 协作 (2周)
  ↓
阶段七：LLMOps 与评估体系 (2周)
  ↓
阶段八：生产级工程化 (持续)
```

---

## 阶段一：基础认知与跑通基本链路

### 🎯 学习目标
- 理解 LLM 的本质与能力边界
- 能用代码与大模型对话（非 Playground）
- 理解 Agent 的核心公式：`Agent = LLM + Planning + Memory + Tools`

### 📚 核心知识点
1. **LLM 是什么**：本质是一个输入文本 → 输出文本的函数
2. **模型类型**：LLM、Embedding Model、多模态模型的区别
3. **模型获取方式**：开源（本地部署）vs 闭源（API 调用）
4. **关键概念**：Token、Temperature、Top-p、Context Window
5. **Agent 四大组件**：Planning（规划）、Memory（记忆）、Tools（工具）、LLM（大脑）

### 🛠 实践项目
- 注册 OpenAI/阿里百炼/DeepSeek API
- 用 Python 写一个能调用 API 的简单 Chatbot
- 对比 3 个不同模型（如 GPT-4o、Claude、Qwen）在相同 prompt 下的表现

### ✅ 评估测试（阶段一考核）

**理论题：**
1. 用自己的话解释：LLM 和 Embedding 模型分别做什么？它们之间是什么关系？
2. Token 是什么？为什么 API 按 Token 计费？如何估算一段文本的 Token 数量？
3. Temperature 参数调高和调低分别有什么效果？什么场景适合高温？什么适合低温？

**实操题：**
```python
# 完成以下代码，实现一个基础的 API 调用
# 要求：
# 1. 使用 requests 或 SDK 调用大模型 API
# 2. 支持多轮对话（维护对话历史）
# 3. 能设置 temperature 和 max_tokens

import requests

class SimpleChatBot:
    def __init__(self, api_key, base_url, model):
        pass
    
    def chat(self, user_message, system_prompt=""):
        """返回模型回复"""
        pass
    
    def get_conversation_history(self):
        """返回完整对话历史"""
        pass

# 测试用例
bot = SimpleChatBot(api_key="your_key", base_url="https://...", model="gpt-4o")
bot.chat("你好，请用一句话介绍你自己", system_prompt="你是一个简洁的助手，回答不超过50字")
assert len(bot.get_conversation_history()) == 2
```

**通过标准**：
- 理论题：能用自己的话解释清楚核心概念（不要求精确术语）
- 实操题：代码能正常运行，能成功调用 API 并返回回复

---

## 阶段二：Prompt Engineering 与推理规划

### 🎯 学习目标
- 掌握结构化 Prompt 编写
- 理解并应用 CoT（思维链）、Few-shot、ReAct
- 能强制模型输出结构化数据（JSON）

### 📚 核心知识点
1. **Prompt 基本原则**：清晰、具体、分步骤、给示例
2. **Zero-shot vs Few-shot**：何时给示例、给几个示例、示例的选择标准
3. **Chain of Thought (CoT)**：让模型"一步步思考"，提升复杂推理准确率
4. **结构化输出**：强制 JSON/XML 格式输出，便于代码解析
5. **System Prompt 设计**：角色设定、行为约束、安全护栏

### 🛠 实践项目
- 构建一个 JSON 输出提取器：模型必须输出指定 schema 的 JSON
- 实现一个 CoT 推理器：让模型先输出推理过程，再给出答案
- 对比测试：同一问题用 Zero-shot / Few-shot / CoT 三种方式的效果差异

### ✅ 评估测试（阶段二考核）

**实操题 1：结构化 Prompt**
```
任务：写一个 system prompt，让大模型充当"新闻摘要助手"
要求：
1. 输入一篇新闻，输出包含：标题、摘要（100字内）、分类、情感倾向（正面/负面/中性）
2. 输出必须是严格合法的 JSON，能被 json.loads() 解析
3. 如果新闻信息不足，字段用 null 填充，不能编造
4. 分类只能是：科技/财经/体育/娱乐/政治/其他

写出完整的 prompt，并测试至少 3 篇不同类型的新闻
```

**实操题 2：CoT 推理**
```python
# 给定以下数学/逻辑问题，实现一个 CoT 推理函数
# 要求：让模型先输出 "思考过程"，再输出 "最终答案"
# 最后用正则表达式从输出中提取答案并验证

questions = [
    "一个农场有鸡和兔子共35个头，94只脚。鸡和兔子各有多少只？",
    "小明比小红大3岁，小红比小刚小2岁，小明15岁，小刚几岁？",
    "如果3只猫3分钟抓3只老鼠，那么100只猫抓100只老鼠需要几分钟？"
]

def cot_reasoning(question: str) -> dict:
    """
    返回 {
        "reasoning": "模型的思考过程",
        "answer": "提取的最终答案"
    }
    """
    pass

# 验证：检查答案是否正确
assert cot_reasoning(questions[0])["answer"] == "鸡23只，兔子12只"
```

**实操题 3：Few-shot 设计**
```
任务：设计一个情感分析的 few-shot prompt
要求：
1. 给出 5 个不同情感（正面/负面/中性）的示例
2. 示例要覆盖边缘情况（如反讽、混合情感）
3. 测试以下句子，验证准确率：
   - "这个产品质量还行，就是贵了点"（混合→偏负面）
   - "呵呵，你们的服务真是'太好了'"（反讽→负面）
   - "今天天气不错"（中性）
```

**通过标准**：
- 能独立编写结构化的、可复用的 prompt 模板
- CoT 能正确引导模型输出推理过程
- JSON 输出 100% 可解析（无格式错误）

---

## 阶段三：RAG 架构（检索增强生成）

### 🎯 学习目标
- 完整掌握 RAG 链路：文档 → 切分 → Embedding → 向量库 → 检索 → 生成
- 理解并能实现文档切分策略、混合检索、重排序
- 了解 Agentic RAG 与标准 RAG 的区别

### 📚 核心知识点
1. **RAG 完整链路**：
   ```
   文档 → 分块(Chunking) → Embedding → 存入向量数据库
   用户问题 → Embedding → 向量检索 → (可选: Reranker重排序) → 构建Prompt → LLM生成
   ```
2. **Chunking 策略**：固定长度、语义分块、递归分块、Markdown 分块
3. **向量数据库**：Chroma（轻量）、Milvus（生产级）、Pinecone（云端）
4. **Embedding 模型**：text-embedding-3-small、bge-m3、m3e
5. **检索优化**：混合检索（BM25 + 向量）、MMR（最大边际相关性）、Reranker
6. **标准 RAG vs Agentic RAG**：固定流程 vs 智能循环检索

### 🛠 实践项目
- 搭建一个本地知识库问答系统（使用 LangChain + Chroma + bge-m3）
- 实现混合检索（关键词检索 + 向量检索 + Reranker）
- 对比不同 chunking 策略对检索质量的影响

### ✅ 评估测试（阶段三考核）

**实操题：构建完整 RAG 系统**
```python
# 任务：从零搭建一个 RAG 问答系统
# 给定文档：一份 Python 编程教程（约5000字）
# 要求实现以下功能：

class RAGSystem:
    def __init__(self):
        self.vector_store = None
        self.embedding_model = None
        self.llm = None
    
    def ingest_documents(self, documents: list[str], chunk_size=500, chunk_overlap=50):
        """
        1. 对文档进行分块
        2. 生成 Embedding
        3. 存入向量数据库
        """
        pass
    
    def query(self, question: str, top_k=3) -> str:
        """
        1. 将问题转为向量
        2. 检索最相关的 chunks
        3. 构建 prompt（包含检索到的上下文）
        4. 调用 LLM 生成答案
        5. 要求答案必须基于检索内容，不能编造
        """
        pass
    
    def query_with_citation(self, question: str) -> dict:
        """
        返回答案的同时标注引用来源（哪个 chunk 的第几段）
        格式：{
            "answer": "回答内容",
            "citations": [
                {"chunk_id": 3, "text": "原文引用..."},
                {"chunk_id": 7, "text": "原文引用..."}
            ]
        }
        """
        pass

# 测试场景：
# 1. 基础问答："Python 中列表和元组有什么区别？"
# 2. 复杂问答："如果我要处理大量数据，应该用列表还是数组？为什么？"
# 3. 不在文档中的问题："Java 和 Python 哪个更适合大数据？" → 应回答"不知道"或说明文档中未涉及
```

**理论题：**
1. 为什么不能把整篇文档直接塞进 prompt？Chunk 大小设置不当会有什么后果？
2. 向量检索和关键词检索各有什么优劣？为什么需要混合检索？
3. Reranker 的作用是什么？它和 Embedding 模型有什么区别？
4. 什么情况下 RAG 会失败？列举 3 种常见失败场景及解决方案

**通过标准**：
- RAG 系统能正确回答文档内的问题
- 对文档外的问题不会胡编乱造
- 能提供引用来源
- 能解释 RAG 链路每个环节的作用

---

## 阶段四：工具调用与 Function Calling

### 🎯 学习目标
- 掌握 Function Calling 完整流程：工具描述 → 模型选择 → 参数解析 → 执行 → 结果回填
- 能用 JSON Schema 定义工具
- 理解 MCP（Model Context Protocol）协议

### 📚 核心知识点
1. **Function Calling 原理**：模型输出结构化的工具调用请求，而非文本回复
2. **工具描述**：用 JSON Schema 定义工具的名称、参数、用途
3. **解析与校验**：校验参数类型、必填项、值域范围
4. **执行与治理**：超时、重试、熔断、权限控制
5. **工具管理**：工具太多时如何做 Top-K 筛选
6. **MCP 协议**：标准化的工具注册与发现协议

### 🛠 实践项目
- 实现一个能调用天气 API、计算器、搜索工具的 Agent
- 设计一个工具注册中心，支持动态添加工具
- 实现参数校验层，防止脏参数打到业务接口

### ✅ 评估测试（阶段四考核）

**实操题：构建 Function Calling 系统**
```python
import json

# 定义以下工具：
TOOLS = [
    {
        "name": "get_weather",
        "description": "查询指定城市的天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市名，如'北京'"},
                "date": {"type": "string", "description": "日期，格式 YYYY-MM-DD，默认为今天"}
            },
            "required": ["city"]
        }
    },
    {
        "name": "calculate",
        "description": "执行数学计算",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "数学表达式，如 '2 + 3 * 4'"}
            },
            "required": ["expression"]
        }
    },
    {
        "name": "search_web",
        "description": "搜索网络信息",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "num_results": {"type": "integer", "description": "返回结果数，1-10", "default": 5}
            },
            "required": ["query"]
        }
    }
]

class FunctionCallingAgent:
    def __init__(self, tools: list, api_key: str):
        self.tools = tools
        self.api_key = api_key
    
    def parse_tool_call(self, llm_response: dict) -> dict:
        """
        解析 LLM 返回的工具调用请求
        返回：{"tool_name": "...", "arguments": {...}}
        如果不需要调用工具，返回 None
        """
        pass
    
    def validate_parameters(self, tool_name: str, args: dict) -> tuple[bool, str]:
        """
        校验参数是否符合 JSON Schema 定义
        返回：(是否合法, 错误信息)
        """
        pass
    
    def execute_tool(self, tool_name: str, args: dict) -> dict:
        """
        执行工具并返回结果
        需要实现错误处理（超时、API错误等）
        """
        pass
    
    def chat_with_tools(self, user_message: str) -> str:
        """
        完整流程：
        1. 用户输入 → LLM（带工具描述）
        2. 如果 LLM 要求调用工具：
           a. 解析工具调用
           b. 校验参数
           c. 执行工具
           d. 将结果返回给 LLM
           e. 获取最终回复
        3. 返回最终回复给用户
        """
        pass

# 测试用例：
agent = FunctionCallingAgent(TOOLS, api_key="...")

# 1. 需要调用工具的情况
response = agent.chat_with_tools("今天北京天气怎么样？")
# 应该成功返回天气信息

# 2. 不需要调用工具的情况
response = agent.chat_with_tools("你好，介绍一下你自己")
# 应该直接回答，不调用工具

# 3. 参数校验
valid, error = agent.validate_parameters("calculate", {"expression": "2 + 3"})
assert valid == True

valid, error = agent.validate_parameters("calculate", {})
assert valid == False  # expression 是必填的

# 4. 多步工具调用（需要计算+天气对比）
response = agent.chat_with_tools("北京和上海的温差是多少？先查两地天气再计算")
# 应该依次调用 get_weather(北京), get_weather(上海), calculate
```

**理论题：**
1. 为什么不能直接把 100 个工具的描述都塞进 prompt？该如何解决？
2. 工具调用失败（超时、返回错误数据）时应该怎么处理？
3. Function Calling 和让模型自己决定要不要调工具（如 ReAct）有什么区别？

**通过标准**：
- 能独立完成"描述→解析→校验→执行→回填"全流程
- 参数校验能拦截非法输入
- 能处理工具调用失败的异常情况

---

## 阶段五：Agent 范式与编排

### 🎯 学习目标
- 掌握 ReAct 范式（推理+行动循环）
- 理解并实现 Agent 的工作循环：规划 → 执行 → 观察 → 调整
- 能使用 LangChain / LangGraph 构建 Agent
- 理解 Workflow vs Agent vs Multi-Agent 的区别与选型

### 📚 核心知识点
1. **ReAct 模式**：Thought → Action → Observation → Thought → ... → Final Answer
2. **Agent 工作循环**：
   ```
   接收目标 → 规划步骤 → 执行第一步 → 观察结果 → 
   判断是否完成 → 未完成则继续规划 → ... → 返回结果
   ```
3. **记忆系统**：短期记忆（Context Window）、长期记忆（Vector DB）
4. **LangGraph 核心概念**：State、Node、Edge、Condition、Graph
5. **三种编排方式对比**：
   - Workflow：固定流程，高可控性
   - Agent：灵活判断，中等可控性
   - Multi-Agent：分工协作，低可控性但高能力

### 🛠 实践项目
- 用 LangGraph 实现一个 ReAct Agent
- 构建一个能完成多步任务的 Agent（如：查天气→决定穿衣建议→生成出行清单）
- 实现 Agent 的短期记忆（对话历史管理）和长期记忆（关键信息持久化）

### ✅ 评估测试（阶段五考核）

**实操题：实现 ReAct Agent**
```python
class ReActAgent:
    """
    实现 ReAct 模式的 Agent
    
    工作流程：
    1. 接收用户目标
    2. 思考（Thought）：分析当前状态，决定下一步
    3. 行动（Action）：调用工具或给出最终答案
    4. 观察（Observation）：获取行动结果
    5. 重复 2-4，直到达成目标或达到最大步数
    """
    
    MAX_STEPS = 10  # 最大循环步数，防止无限循环
    
    def __init__(self, tools: list, api_key: str):
        self.tools = tools
        self.api_key = api_key
    
    def run(self, goal: str) -> dict:
        """
        执行 ReAct 循环
        
        返回：{
            "success": bool,
            "result": str,
            "steps": [
                {"step": 1, "thought": "...", "action": "...", "observation": "..."},
                ...
            ]
        }
        """
        pass
    
    def _should_stop(self, steps: list) -> bool:
        """判断是否应该停止循环"""
        pass
    
    def _extract_final_answer(self, last_step: dict) -> str:
        """从最后一步中提取最终答案"""
        pass

# 测试场景：
agent = ReActAgent(TOOLS, api_key="...")

# 场景 1：简单查询
result = agent.run("今天北京的天气怎么样？")
assert result["success"] == True
assert len(result["steps"]) <= 3  # 应该只需要 1-2 步

# 场景 2：多步推理
result = agent.run("北京和上海哪个城市今天更热？温差多少？")
assert result["success"] == True
assert len(result["steps"]) >= 3  # 需要多次工具调用

# 场景 3：需要计算
result = agent.run("如果我有 1000 元，每天花掉 1/3，3 天后还剩多少？")
assert result["success"] == True
assert "370" in result["result"] or "370.37" in result["result"]  # 1000 * (2/3)^3 ≈ 296

# 场景 4：防止无限循环
result = agent.run("不断重复说'你好'，重复100次")
assert len(result["steps"]) <= ReActAgent.MAX_STEPS  # 应该在 MAX_STEPS 后停止
```

**实操题：LangGraph 状态机**
```
任务：使用 LangGraph 构建一个旅游规划 Agent

状态定义：
- user_input: 用户的旅游需求
- destinations: 候选目的地列表
- selected_destination: 最终选择
- itinerary: 行程计划
- budget_check: 预算是否通过
- final_plan: 最终方案

节点：
1. understand_intent: 理解用户需求
2. search_destinations: 搜索候选目的地
3. select_destination: 用户选择目的地
4. plan_itinerary: 制定行程
5. check_budget: 检查预算
6. revise_plan: 如果超预算，修改方案
7. generate_final_plan: 生成最终方案

要求：
- 如果预算不通过，走 revise_plan → check_budget 循环（最多3次）
- 如果3次仍超预算，给出"预算不足"的提示
- 输出最终方案，包含目的地、行程、预估费用
```

**理论题：**
1. ReAct 循环中，什么时候应该停止？列举 3 种停止条件
2. 什么场景适合用 Workflow？什么适合用 Agent？给出具体例子
3. Agent 的"幻觉"在工具调用场景下会如何表现？如何防范？

**通过标准**：
- ReAct Agent 能完成多步推理任务
- 能正确处理无限循环（MAX_STEPS 限制）
- 能清晰描述每一步的 Thought/Action/Observation
- 理解 Workflow 和 Agent 的适用场景

---

## 阶段六：Multi-Agent 协作

### 🎯 学习目标
- 理解 Multi-Agent 的核心模式：协作、辩论、层级
- 能使用 AutoGen / LangGraph 实现多智能体系统
- 掌握 Agent 间通信、任务分配、冲突解决

### 📚 核心知识点
1. **Multi-Agent 模式**：
   - 协作模式：多个 Agent 分工合作完成同一任务
   - 辩论模式：多个 Agent 对同一问题给出不同观点，综合决策
   - 层级模式：Manager Agent 分配任务给 Worker Agents
2. **通信机制**：消息传递、共享状态、事件总线
3. **冲突解决**：投票、仲裁、优先级
4. **AutoGen 核心概念**：UserProxyAgent、AssistantAgent、GroupChat
5. **MetaGPT 核心概念**：SOP（标准作业程序）代码化

### 🛠 实践项目
- 实现一个"代码评审" Multi-Agent 系统：Coder → Reviewer → Fixer 协作
- 实现一个"研究报告"生成系统：Researcher → Writer → Editor 协作

### ✅ 评估测试（阶段六考核）

**实操题：多智能体代码评审系统**
```python
class CodeReviewMultiAgent:
    """
    实现一个代码评审的多智能体系统
    
    Agent 角色：
    1. Coder: 根据需求编写代码
    2. Reviewer: 审查代码，找出问题
    3. Fixer: 根据审查意见修改代码
    4. Tester: 验证修改后的代码
    """
    
    def __init__(self, api_key: str):
        self.api_key = api_key
    
    def run(self, requirement: str) -> dict:
        """
        执行多智能体协作流程
        
        返回：{
            "initial_code": Coder 的初始代码,
            "review_comments": Reviewer 的审查意见,
            "fixed_code": Fixer 的修改代码,
            "test_result": Tester 的验证结果,
            "final_code": 最终代码,
            "iterations": 循环次数
        }
        """
        pass

# 测试场景：
system = CodeReviewMultiAgent(api_key="...")

# 场景：实现一个快速排序算法
result = system.run("用 Python 实现一个快速排序函数，要求支持自定义比较器")

assert result["final_code"] is not None
assert result["iterations"] >= 1  # 至少经过一次审查
assert "test_result" in result
```

**理论题：**
1. 什么时候需要 Multi-Agent？单 Agent 搞不定的典型场景有哪些？
2. Multi-Agent 的主要挑战是什么？（提示：从可控性、成本、调试难度角度）
3. 如何防止 Multi-Agent 系统出现循环依赖或死锁？

**通过标准**：
- 多 Agent 能完成协作任务
- 能正确传递上下文和状态
- 有合理的终止条件

---

## 阶段七：LLMOps 与评估体系

### 🎯 学习目标
- 掌握 Agent 评估方法：Golden Dataset、自动化评估、人工评估
- 能构建评估集并进行 A/B 测试
- 了解 Ragas、TruLens 等评估框架
- 掌握 Agent 监控与日志追踪

### 📚 核心知识点
1. **评估维度**：
   - 准确性（Factuality）：回答是否正确
   - 相关性（Relevance）：是否切题
   - 完整性（Completeness）：是否覆盖所有要点
   - 一致性（Consistency）：相同问题回答是否一致
2. **Golden Dataset**：构建包含输入、预期输出、中间推理步骤的测试集
3. **自动化评估**：
   - Ragas：RAG 质量评估（信实度 Faithfulness、相关性 Answer Relevance）
   - TruLens：多维度评估
   - LLM-as-a-Judge：用更强的模型评估弱模型的输出
4. **监控与追踪**：
   - LangSmith：调用链路追踪
   - 日志记录：Token 消耗、延迟、错误率
   - 告警：异常行为检测

### 🛠 实践项目
- 为阶段三的 RAG 系统构建评估集（至少 20 条）
- 用自动化评估方法衡量 RAG 系统的回答质量
- 对比不同 chunk_size 对评估指标的影响

### ✅ 评估测试（阶段七考核）

**实操题：构建评估体系**
```python
class AgentEvaluator:
    """
    构建 Agent 评估系统
    """
    
    def __init__(self, eval_model_api_key: str):
        self.eval_model_api_key = eval_model_api_key
    
    def build_golden_dataset(self) -> list[dict]:
        """
        构建 Golden Dataset
        格式：[
            {
                "question": "问题",
                "expected_answer": "预期答案",
                "required_context": ["必需的上下文片段"],
                "difficulty": "easy/medium/hard"
            },
            ...
        ]
        至少包含 20 条
        """
        pass
    
    def evaluate_rag(self, rag_system, dataset: list[dict]) -> dict:
        """
        评估 RAG 系统
        
        评估维度：
        1. Faithfulness（信实度）：回答是否基于检索到的上下文，无编造
        2. Answer Relevance（答案相关性）：回答是否切题
        3. Context Precision（上下文精确度）：检索到的上下文是否相关
        4. Context Recall（上下文召回率）：是否检索到了所有必要信息
        
        返回：{
            "faithfulness": 0.85,
            "answer_relevance": 0.92,
            "context_precision": 0.78,
            "context_recall": 0.88,
            "overall_score": 0.86,
            "per_question_results": [...]
        }
        """
        pass
    
    def compare_configs(self, rag_system, config_a: dict, config_b: dict, dataset: list[dict]) -> dict:
        """
        A/B 测试：对比两种配置的效果
        例如：chunk_size=500 vs chunk_size=1000
        
        返回：{
            "config_a_scores": {...},
            "config_b_scores": {...},
            "winner": "config_a" or "config_b",
            "improvement": {"faithfulness": +0.05, ...}
        }
        """
        pass

# 测试场景：
evaluator = AgentEvaluator(api_key="...")
dataset = evaluator.build_golden_dataset()
assert len(dataset) >= 20

# 评估 RAG 系统
results = evaluator.evaluate_rag(rag_system, dataset)
assert 0 <= results["overall_score"] <= 1

# A/B 测试
comparison = evaluator.compare_configs(
    rag_system,
    {"chunk_size": 500, "top_k": 3},
    {"chunk_size": 1000, "top_k": 5},
    dataset
)
assert comparison["winner"] in ["config_a", "config_b"]
```

**理论题：**
1. LLM-as-a-Judge 有什么局限性？如何缓解评估偏差？
2. 什么样的测试用例算"好"的 Golden Dataset 样本？
3. 在生产环境中，如何持续监控 Agent 的质量？

**通过标准**：
- 能构建覆盖多种场景的评估集
- 能用量化指标评估 RAG/Agent 质量
- 能进行 A/B 测试并得出有数据支撑的结论

---

## 阶段八：生产级工程化

### 🎯 学习目标
- 掌握 Agent 生产部署的关键问题：成本优化、延迟优化、安全护栏
- 理解并实现 AI Gateway 路由
- 掌握 Prompt 版本管理
- 了解端侧 Agent 部署

### 📚 核心知识点
1. **成本优化**：
   - 模型路由：简单任务走小模型，复杂任务走大模型
   - 缓存：相同问题缓存回复
   - Token 预算与监控
2. **延迟优化**：
   - 流式输出（Streaming）
   - 并行工具调用
   - 预计算与缓存
3. **安全护栏（Guardrails）**：
   - Prompt Injection 防护
   - 输出过滤
   - 权限控制
   - 敏感操作二次确认
4. **AI Gateway**：统一接入多模型供应商，做路由、限流、监控
5. **Prompt 版本管理**：Prompt Registry、A/B 测试、灰度发布
6. **可观测性**：调用链路、指标监控、异常告警

### 🛠 实践项目
- 搭建一个 AI Gateway，支持 GPT-4o / Claude / Qwen 三模型路由
- 为阶段五的 Agent 添加安全护栏
- 实现 Token 消耗的实时监控面板

### ✅ 评估测试（阶段八考核）

**实操题：生产级 Agent 配置**
```
任务：为以下场景设计生产级 Agent 架构

场景：智能客服系统
- 日均 10,000 次对话
- 需要回答产品 FAQ、处理订单查询、支持退款申请
- 退款需要人工二次确认
- 预算：月 API 费用不超过 5,000 元
- 要求 95% 的请求在 3 秒内返回

要求回答：
1. 模型选型与路由策略
2. 缓存策略设计
3. 安全护栏设计（至少 3 层）
4. 监控指标定义（至少 5 个核心指标）
5. 异常处理方案（模型宕机、超时、返回不当内容）
6. 成本预估与优化方案
```

**理论题：**
1. 如何防止 Prompt Injection 攻击？举例说明攻击方式和防御策略
2. Agent 生产环境中，什么指标最重要？为什么？
3. 如何设计一个"优雅降级"方案？当大模型不可用时怎么办？

**通过标准**：
- 架构设计合理，能覆盖高并发场景
- 安全措施全面
- 成本可控
- 有完整的异常处理方案

---

## 📊 总体评估矩阵

完成所有阶段后，用以下矩阵自评：

| 能力维度 | 入门 (1) | 熟练 (2) | 精通 (3) | 自评 |
|---------|---------|---------|---------|------|
| API 调用与基础对话 | | | | |
| Prompt Engineering | | | | |
| RAG 架构与实现 | | | | |
| Function Calling | | | | |
| ReAct Agent | | | | |
| LangGraph 编排 | | | | |
| Multi-Agent | | | | |
| 评估体系构建 | | | | |
| 生产部署与运维 | | | | |

**评分标准**：
- **入门 (1)**：能跟着教程完成，能解释基本概念
- **熟练 (2)**：能独立从零实现，能解决常见问题
- **精通 (3)**：能设计架构、做技术选型、解决复杂问题

**达标线**：
- 初级 Agent 工程师：前 5 项 ≥ 2
- 中级 Agent 工程师：前 7 项 ≥ 2，后 2 项 ≥ 1
- 高级/架构师：全部 ≥ 2，至少 3 项 = 3

---

## 🎯 推荐学习资源

### 官方文档
- [LangChain Docs](https://python.langchain.com/)
- [LangGraph Docs](https://langchain-ai.github.io/langgraph/)
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)

### 开源项目
- LangChain / LangGraph
- LlamaIndex
- AutoGen (Microsoft)
- Chroma / Milvus
- Ollama (本地模型部署)

### 评估工具
- Ragas
- TruLens
- LangSmith
- Arize Phoenix
