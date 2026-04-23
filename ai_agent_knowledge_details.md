# AI Agent 开发知识详解

> 这是学习路线的配套知识库，每个章节对应一个学习阶段，包含深度原理解析、代码实现、常见坑点和面试高频问题。

---

## 📑 目录

- [阶段一：LLM 基础](#阶段一llm-基础)
  - [1.1 LLM 的本质](#11-llm-的本质)
  - [1.2 Token 机制详解](#12-token-机制详解)
  - [1.3 核心参数深入理解](#13-核心参数深入理解)
  - [1.4 模型选型决策树](#14-模型选型决策树)
  - [1.5 Agent 四大组件详解](#15-agent-四大组件详解)
  - [1.6 API 调用最佳实践](#16-api-调用最佳实践)
- [阶段二：Prompt Engineering](#阶段二prompt-engineering)
  - [2.1 Prompt 的 7 层结构](#21-prompt-的-7-层结构)
  - [2.2 Few-shot 的精确打法](#22-few-shot-的精确打法)
  - [2.3 Chain of Thought 深入](#23-chain-of-thought-深入)
  - [2.4 结构化输出强制保证](#24-结构化输出强制保证)
  - [2.5 System Prompt 设计模式](#25-system-prompt-设计模式)
  - [2.6 Prompt 调试方法论](#26-prompt-调试方法论)
- [阶段三：RAG 架构](#阶段三rag-架构)
  - [3.1 RAG 链路逐环节拆解](#31-rag-链路逐环节拆解)
  - [3.2 Chunking 策略对比](#32-chunking-策略对比)
  - [3.3 Embedding 模型选型](#33-embedding-模型选型)
  - [3.4 向量数据库深入](#34-向量数据库深入)
  - [3.5 检索优化全景](#35-检索优化全景)
  - [3.6 RAG 常见失败模式](#36-rag-常见失败模式)
  - [3.7 混合检索实现](#37-混合检索实现)
- [阶段四：Function Calling](#阶段四function-calling)
  - [4.1 原理与协议](#41-原理与协议)
  - [4.2 JSON Schema 规范](#42-json-schema-规范)
  - [4.3 参数校验层](#43-参数校验层)
  - [4.4 工具治理](#44-工具治理)
  - [4.5 工具路由与 Top-K](#45-工具路由与-top-k)
  - [4.6 MCP 协议详解](#46-mcp-协议详解)
- [阶段五：Agent 范式](#阶段五agent-范式)
  - [5.1 ReAct 完整拆解](#51-react-完整拆解)
  - [5.2 记忆系统设计](#52-记忆系统设计)
  - [5.3 LangGraph 核心概念](#53-langgraph-核心概念)
  - [5.4 编排方式选型](#54-编排方式选型)
  - [5.5 无限循环防护](#55-无限循环防护)
- [阶段六：Multi-Agent](#阶段六multi-agent)
  - [6.1 核心协作模式](#61-核心协作模式)
  - [6.2 AutoGen 架构](#62-autogen-架构)
  - [6.3 通信与仲裁](#63-通信与仲裁)
  - [6.4 死锁与循环依赖](#64-死锁与循环依赖)
- [阶段七：LLMOps 与评估](#阶段七llmops-与评估)
  - [7.1 评估维度详解](#71-评估维度详解)
  - [7.2 Golden Dataset 构建](#72-golden-dataset-构建)
  - [7.3 Ragas 评估框架](#73-ragas-评估框架)
  - [7.4 LLM-as-a-Judge](#74-llm-as-a-judge)
  - [7.5 监控与追踪](#75-监控与追踪)
- [阶段八：生产工程化](#阶段八生产工程化)
  - [8.1 成本优化](#81-成本优化)
  - [8.2 延迟优化](#82-延迟优化)
  - [8.3 安全护栏](#83-安全护栏)
  - [8.4 AI Gateway](#84-ai-gateway)
  - [8.5 优雅降级](#85-优雅降级)

---

## 阶段一：LLM 基础

### 1.1 LLM 的本质

**一句话定义**：LLM（Large Language Model）是一个基于 Transformer 架构的自回归语言模型，本质是一个 `P(next_token | previous_tokens)` 的概率分布函数。

**关键理解**：

```
输入：["你", "好", "，", "今", "天"]
     ↓
模型：计算下一个 token 的概率分布
     ↓
输出：{"天": 0.35, "气": 0.25, "工": 0.15, "见": 0.10, ...}
     ↓
采样：根据 temperature 和 top_p 策略选择一个 token
     ↓
追加到输入 → 重复以上过程 → 直到遇到结束 token
```

**自回归的本质**：
- 模型不是"想好了再说"，而是一个字一个字"猜"出来的
- 每次只预测下一个 token，然后把结果追加到输入中，再预测下一个
- 这意味着：如果前面生成错了，后面会沿着错误继续走（错误传播）

**为什么会有幻觉**：
1. 训练数据中存在错误/矛盾信息 → 模型学到的概率分布本身就有问题
2. 长尾知识训练不足 → 对不常见的问题，模型给出的是"看起来合理"的回答
3. 概率采样 → 即使是正确的概率分布，采样也可能选到错误的路径
4. 没有"不知道"的概念 → 训练时模型总是被要求输出答案，没有学会说"我不知道"

### 1.2 Token 机制详解

**什么是 Token**：
- Token 是 LLM 处理文本的基本单位，不是字，也不是词
- 中文：通常 1 个汉字 = 1-2 个 token（不同模型的 tokenizer 不同）
- 英文：通常 1 个单词 = 1 个 token，但也可能被拆成 subword
- 示例：`"Hello world"` → `["Hello", " world"]` (2 tokens)
- 示例：`"你好世界"` → `["你", "好", "世", "界"]` (4 tokens, tiktoken)

**为什么按 Token 计费**：
- Token 是模型计算的原子单位，每次推理的算力消耗与 token 数量成正比
- 输入 token（prompt）+ 输出 token（completion）都计费
- 不同模型 token 价格不同，通常：模型越大/越新 → 单价越高

**Token 估算方法**：
```python
# 快速估算（无需精确分词）
# 英文：1 token ≈ 4 字符 ≈ 0.75 个单词
# 中文：1 token ≈ 1-1.5 个汉字

def estimate_tokens(text: str) -> int:
    """快速估算 token 数量"""
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    english_words = len(text.split())
    # 粗略估算
    return int(chinese_chars * 1.2 + english_words * 1.3)

# 精确计算（使用 tiktoken）
import tiktoken
encoder = tiktoken.encoding_for_model("gpt-4o")
tokens = encoder.encode("Hello 世界")
print(len(tokens))  # 精确 token 数
```

**Context Window（上下文窗口）**：
- 模型一次能处理的最大 token 数（输入 + 输出）
- GPT-4o: 128K tokens（约 96,000 汉字）
- Claude 3.5 Sonnet: 200K tokens
- 注意：Context Window ≠ 模型在所有位置都有相同的注意力质量
  - 通常开头和结尾的 token 被关注得更多（"lost in the middle"现象）

### 1.3 核心参数深入理解

#### Temperature（温度）

```
Temperature 控制输出分布的"尖锐程度"

T = 0.0：选择概率最高的 token → 确定性最强，每次输出几乎相同
T = 0.3：略微随机 → 适合代码生成、数据提取
T = 0.7：中等随机 → 适合创意写作、头脑风暴
T = 1.0：高随机 → 非常适合创意内容
T > 1.0：极高随机 → 输出可能不稳定
```

**内部原理**：
```python
import numpy as np

def apply_temperature(logits, temperature):
    """Temperature 如何影响采样"""
    if temperature == 0:
        return np.argmax(logits)  # Greedy decoding
    scaled_logits = logits / temperature
    probs = np.exp(scaled_logits) / np.sum(np.exp(scaled_logits))  # Softmax
    return np.random.choice(len(logits), p=probs)
```

#### Top-p（核采样，Nucleus Sampling）

```
Top-p 只考虑累积概率达到 p 的最小 token 集合

Top-p = 0.9：只从累积概率 90% 的 token 中采样
Top-p = 1.0：从所有 token 中采样（等同于关闭 Top-p）
```

**Temperature vs Top-p**：
- Temperature 是全局缩放，影响所有 token 的相对概率
- Top-p 是截断，直接排除低概率 token
- 通常建议：**调 temperature 控制创意度，top-p 设为 0.9 或 0.95**

#### Max Tokens

- 控制模型最多生成多少 token
- 不保证一定生成这么多，只是上限
- 设置过小可能导致回答被截断
- **建议**：根据预期输出长度设置，留出余量

#### Frequency Penalty / Presence Penalty

- **Frequency Penalty**（-2.0 ~ 2.0）：惩罚已经出现过的 token，值越高越不重复
- **Presence Penalty**（-2.0 ~ 2.0）：惩罚已经出现过的 token（不考虑次数），值越高越倾向于引入新话题
- **使用场景**：让模型不要车轱辘话来回说时，适当调高

### 1.4 模型选型决策树

```
需要最强的推理/复杂任务能力？
  ├─ 是 → GPT-4o / Claude 3.5 Sonnet / o1（闭源）
  │
  └─ 否 → 考虑以下因素：
      ├─ 数据不能出内网？
      │   ├─ 是 → 开源模型私有部署（Qwen / DeepSeek / LLaMA）
      │   └─ 否 → 继续判断
      │
      ├─ 调用量是否很大（>100K tokens/天）？
      │   ├─ 是 → 开源模型 + 自建推理服务（单次成本更低）
      │   └─ 否 → API 调用（按量付费更划算）
      │
      ├─ 是否需要多模态（图片/音频）？
      │   ├─ 是 → GPT-4o / Qwen-VL / Claude
      │   └─ 否 → 纯文本模型即可
      │
      ├─ 需要中文能力强的？
      │   ├─ 是 → Qwen（通义千问）/ DeepSeek / Kimi
      │   └─ 否 → GPT-4o / Claude
      │
      └─ 预算敏感？
          ├─ 是 → 开源小模型（Qwen2.5-7B / LLaMA-3-8B）
          └─ 否 → 选最强的
```

**2026年主流模型对比**：

| 模型 | Context | 中文能力 | 推理能力 | 成本 | 适合场景 |
|------|---------|---------|---------|------|---------|
| GPT-4o | 128K | ★★★ | ★★★★★ | 高 | 通用最强 |
| Claude 3.5 | 200K | ★★★ | ★★★★★ | 高 | 长文档/代码 |
| o1/o3 | 200K | ★★ | ★★★★★★ | 极高 | 复杂推理 |
| Qwen3.6 | 128K | ★★★★★ | ★★★★ | 中 | 中文最佳 |
| DeepSeek-V3 | 128K | ★★★★ | ★★★★ | 低 | 性价比 |
| Qwen2.5-7B | 32K | ★★★★ | ★★★ | 极低 | 本地部署 |

### 1.5 Agent 四大组件详解

```
                    ┌─────────────┐
                    │   LLM       │ ← 大脑：推理、决策、生成
                    │  (Core)     │
                    └──────┬──────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
   ┌────▼────┐      ┌─────▼─────┐     ┌──────▼──────┐
   │Planning │      │  Memory   │     │    Tools    │
   │ 规划层  │      │  记忆层   │     │   工具层    │
   └─────────┘      └───────────┘     └─────────────┘
```

**Planning（规划）**：
- 任务拆解：把复杂目标分解为可执行的子任务
- 思维链（CoT）：让模型"一步步思考"
- 反思（Reflection）：执行后评估结果，决定下一步
- 典型模式：ReAct、Plan-and-Solve、Tree of Thoughts

**Memory（记忆）**：
```
短期记忆（Short-term）
  ├─ Context Window：当前对话的完整历史
  ├─ 滑动窗口：只保留最近 N 轮对话
  ├─ 摘要压缩：把长对话压缩成摘要存入 context
  └─ Token 缓冲：维护一个固定大小的 token buffer

长期记忆（Long-term）
  ├─ 向量数据库：存储历史对话的 embedding，按语义检索
  ├─ 实体记忆：记住用户的关键信息（姓名、偏好等）
  ├─ 知识记忆：存储 Agent 学到的领域知识
  └─ 经验记忆：存储过去执行的结果和教训
```

**Tools（工具）**：
- 外部 API 调用（天气、搜索、数据库查询）
- 代码执行（Python REPL、代码解释器）
- 文件读写
- 网络浏览
- MCP（Model Context Protocol）标准化工具

### 1.6 API 调用最佳实践

```python
import openai
import time
from typing import Optional

class RobustLLMClient:
    """生产级 LLM 客户端"""
    
    def __init__(self, api_key: str, base_url: str, model: str):
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_retries = 3
        self.retry_delay = 2  # 秒
        
    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 1000,
        tools: Optional[list] = None,
        stream: bool = False,
    ) -> dict:
        """带重试、超时、流式支持的聊天接口"""
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    stream=stream,
                    timeout=60,  # 60秒超时
                )
                
                if stream:
                    return self._handle_stream(response)
                else:
                    return response.choices[0].message
                    
            except openai.RateLimitError:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))  # 指数退避
                    continue
                raise
            except openai.APIError as e:
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue
                raise RuntimeError(f"API 调用失败 (attempt {attempt + 1}): {e}")
        
    def _handle_stream(self, response):
        """处理流式响应"""
        full_content = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content
        return {"content": full_content}


# ===== 多轮对话的最佳实践 =====

class ConversationManager:
    """多轮对话管理器"""
    
    MAX_CONTEXT_TOKENS = 8000  # 上下文 token 上限
    
    def __init__(self, system_prompt: str):
        self.messages = [{"role": "system", "content": system_prompt}]
        
    def add_user_message(self, content: str):
        self.messages.append({"role": "user", "content": content})
        
    def add_assistant_message(self, content: str):
        self.messages.append({"role": "assistant", "content": content})
    
    def get_messages(self) -> list[dict]:
        """获取消息列表，自动截断过长的历史"""
        return self._trim_messages(self.messages)
    
    def _trim_messages(self, messages: list[dict]) -> list[dict]:
        """
        策略：保留 system prompt + 最近 N 轮对话
        如果仍然超长，对最早的对话做摘要压缩
        """
        # 简化版：保留 system + 最近 N 轮
        system_msg = messages[0]  # 保留 system
        conversation = messages[1:]
        
        # 计算 token 数
        total = self._estimate_tokens(system_msg)
        trimmed = []
        
        # 从后往前保留
        for msg in reversed(conversation):
            tokens = self._estimate_tokens(msg)
            if total + tokens > self.MAX_CONTEXT_TOKENS:
                break
            trimmed.insert(0, msg)
            total += tokens
            
        return [system_msg] + trimmed
    
    def _estimate_tokens(self, msg: dict) -> int:
        text = msg.get("content", "")
        return len(text) * 2 // 3  # 粗略估算
    
    def reset(self):
        """重置对话，保留 system prompt"""
        self.messages = [self.messages[0]]


# ===== 使用示例 =====
manager = ConversationManager(
    system_prompt="你是一个专业的编程助手，回答要简洁准确。"
)

client = RobustLLMClient(
    api_key="your-api-key",
    base_url="https://api.openai.com/v1",
    model="gpt-4o"
)

# 第一轮
manager.add_user_message("Python 中 list 和 tuple 有什么区别？")
response = client.chat(manager.get_messages())
manager.add_assistant_message(response.content)

# 第二轮
manager.add_user_message("那在什么场景下应该优先用 tuple？")
response = client.chat(manager.get_messages())
```

**关键最佳实践**：
1. **永远设置超时**：防止请求永久挂起
2. **指数退避重试**：RateLimit 后用 `delay * 2^attempt` 等待
3. **上下文管理**：不要让消息列表无限增长
4. **流式输出**：长回答时用 stream=True 提升用户体验
5. **错误分类处理**：RateLimit、APIError、Timeout 分别处理

---

## 阶段二：Prompt Engineering

### 2.1 Prompt 的 7 层结构

一个工业级 prompt 应包含以下 7 层（按需裁剪）：

```
┌─────────────────────────────────────────────┐
│ Layer 1: 角色定义 (Role)                     │ ← "你是一个资深的数据分析师..."      │
├─────────────────────────────────────────────┤
│ Layer 2: 任务描述 (Task)                     │ ← "请分析以下销售数据，找出..."      │
├─────────────────────────────────────────────┤
│ Layer 3: 上下文/背景 (Context)               │ ← "这是 Q3 的销售数据，包含..."     │
├─────────────────────────────────────────────┤
│ Layer 4: 输入数据 (Input)                    │ ← [实际数据]                        │
├─────────────────────────────────────────────┤
│ Layer 5: 输出格式 (Output Format)            │ ← "请以 JSON 格式输出，包含以下字段"│
├─────────────────────────────────────────────┤
│ Layer 6: 约束条件 (Constraints)              │ ← "不要编造数据，不确定的填 null"   │
├─────────────────────────────────────────────┤
│ Layer 7: 示例 (Examples / Few-shot)          │ ← "示例输入 → 示例输出"              │
└─────────────────────────────────────────────┘
```

**实战模板**：

```python
PROMPT_TEMPLATE = """\
# 角色
你是一个{role}，拥有{experience}年经验。

# 任务
{task_description}

# 背景信息
{context}

# 输入
{input_data}

# 输出格式
请严格按照以下 JSON Schema 输出：
```json
{json_schema}
```

# 约束条件
1. {constraint_1}
2. {constraint_2}
3. 如果信息不足，对应字段填 null，不要编造
4. 不要输出 JSON 以外的任何文字

# 示例
输入：{example_input}
输出：{example_output}
"""

# 使用
prompt = PROMPT_TEMPLATE.format(
    role="新闻摘要助手",
    experience="10",
    task_description="阅读新闻并提取关键信息",
    context="以下是今天的重要新闻...",
    input_data="科技巨头发布新一代AI芯片...",
    json_schema='{"title": "...", "summary": "...", "category": "..."}',
    constraint_1="摘要不超过100字",
    constraint_2="分类只能是科技/财经/体育/娱乐/政治/其他",
    example_input="苹果公司发布iPhone 16...",
    example_output='{"title": "苹果发布iPhone 16", "summary": "...", "category": "科技"}'
)
```

### 2.2 Few-shot 的精确打法

**核心原则**：
1. **示例数量**：通常 2-5 个最佳，太多会占用 context，太少效果不够
2. **示例选择**：覆盖正常场景 + 边界场景
3. **示例格式**：与真实输入输出格式完全一致
4. **示例顺序**：从简单到复杂，最后一个示例与当前任务最相似（近因效应）

**高质量 Few-shot 设计**：

```python
FEW_SHOT_PROMPT = """\
你是一个情感分析助手。请判断以下文本的情感倾向。

输出格式：{"sentiment": "positive" | "negative" | "neutral", "confidence": 0.0-1.0, "reason": "简短理由"}

示例：

输入："今天天气真好，心情特别愉快！"
输出：{"sentiment": "positive", "confidence": 0.95, "reason": "明确的正面情绪表达"}

输入："这个产品质量还行，就是贵了点，性价比一般。"
输出：{"sentiment": "negative", "confidence": 0.65, "reason": "肯定语气中带有明显的负面评价（贵、性价比低）"}

输入："呵呵，你们的服务真是'太好了'，等了三个小时还没结果。"
输出：{"sentiment": "negative", "confidence": 0.9, "reason": "反讽表达，实际意思是服务很差"}

输入："会议改到下午三点了。"
输出：{"sentiment": "neutral", "confidence": 0.95, "reason": "纯信息陈述，无明显情感倾向"}

输入："这部电影，怎么说呢，剧情确实有亮点，但整体节奏太慢，看到一半差点睡着了，不过配乐还不错。"
输出：{"sentiment": "negative", "confidence": 0.6, "reason": "混合评价，但负面评价（节奏慢、差点睡着）权重更大"}

---
现在请分析以下文本：

输入："{user_input}"
输出："""
```

**Few-shot 的常见陷阱**：

| 陷阱 | 表现 | 解决方案 |
|------|------|---------|
| 示例太少 | 模型不理解任务边界 | 至少 3 个示例 |
| 示例太相似 | 模型泛化能力差 | 覆盖不同场景、不同难度 |
| 示例格式不一致 | 模型输出格式不稳定 | 严格统一格式 |
| 示例本身有错误 | 模型学习错误模式 | 仔细检查每个示例 |
| 示例顺序不当 | 最后一个示例影响最大 | 把最相似的放最后 |
| 示例带偏见 | 模型倾向某个类别 | 各类别示例数量均衡 |

### 2.3 Chain of Thought 深入

**CoT 的原理**：
- 直接让模型回答复杂问题时，模型相当于在"一步"内完成所有推理
- CoT 让模型把推理过程显式地"写出来"，相当于给模型提供了额外的"思考空间"
- 研究表明：CoT 可以将数学推理准确率提升 20-40%

**Zero-shot CoT**（最简单的方式）：
```
问题：{question}
让我们一步步思考。
```

**Few-shot CoT**（效果最好）：
```
问题：一个农场有鸡和兔子共35个头，94只脚。鸡和兔子各有多少只？
思考过程：
1. 设鸡有 x 只，兔子有 y 只
2. 根据头的数量：x + y = 35
3. 根据脚的数量：2x + 4y = 94
4. 从方程2解出：x = 35 - y
5. 代入方程3：2(35-y) + 4y = 94
6. 70 - 2y + 4y = 94
7. 2y = 24，y = 12
8. x = 35 - 12 = 23
答案：鸡23只，兔子12只。

问题：{question}
思考过程：
```

**CoT 的变体**：

| 变体 | 适用场景 | 特点 |
|------|---------|------|
| Zero-shot CoT | 快速验证 | 只需加"让我们一步步思考" |
| Few-shot CoT | 最高准确率 | 需要提供推理示例 |
| Self-Consistency | 需要高可靠性 | 生成多个推理路径，投票选最优 |
| Tree of Thoughts | 复杂规划 | 维护多个推理分支，搜索最优路径 |
| ReAct | 需要工具调用 | 思考 + 行动交替进行 |

**CoT 的注意事项**：
- ⚠️ 会显著增加输出 token 数量（成本 ↑）
- ⚠️ 推理过程本身可能包含错误（需要验证）
- ⚠️ 简单问题不需要 CoT（浪费资源）
- ✅ 数学、逻辑推理、代码调试强烈建议使用
- ✅ 可以让模型先输出 CoT，再用正则提取答案

### 2.4 结构化输出强制保证

**问题**：模型输出 JSON 时经常会出现格式错误（缺少引号、多余的逗号、Markdown 代码块包裹等）

**解决方案（从弱到强）**：

**方案 1：Prompt 层面（最简单但最不可靠）**
```
请输出严格的 JSON 格式，不要包含任何 Markdown 标记或额外文字。
```

**方案 2：输出后处理（推荐）**
```python
import json
import re

def extract_json_from_response(text: str) -> dict:
    """
    从模型回复中提取 JSON，处理各种常见格式问题
    """
    # 1. 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # 2. 提取 ```json ... ``` 代码块
    json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass
    
    # 3. 提取 { ... } 块（找到第一个 { 和最后一个 }）
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end+1])
        except json.JSONDecodeError:
            pass
    
    # 4. 尝试修复常见 JSON 错误
    try:
        # 修复尾部逗号
        fixed = re.sub(r',\s*}', '}', text)
        fixed = re.sub(r',\s*]', ']', fixed)
        # 修复单引号
        fixed = fixed.replace("'", '"')
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass
    
    raise ValueError(f"无法从回复中提取 JSON: {text[:200]}")
```

**方案 3：使用 OpenAI 的 JSON Schema 约束（最可靠）**
```python
# OpenAI API 原生支持 JSON Schema 约束
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[...],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "news_summary",
            "schema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["科技", "财经", "体育", "娱乐", "政治", "其他"]
                    },
                    "sentiment": {"type": "string", "enum": ["正面", "负面", "中性"]}
                },
                "required": ["title", "summary", "category", "sentiment"],
                "additionalProperties": False  # 不允许额外字段
            },
            "strict": True  # 严格模式，强制遵守 schema
        }
    }
)
```

### 2.5 System Prompt 设计模式

**核心原则**：
- 明确：避免模糊的描述（"做得好" → "用简洁的语言回答，不超过 100 字"）
- 具体：给出具体的行为指导
- 结构化：分点列出要求
- 负向约束：明确说"不要做什么"

**常见设计模式**：

**模式 1：角色 + 行为约束**
```
你是一个专业的技术文档撰写助手。

行为准则：
1. 使用准确的技术术语，不使用模糊描述
2. 代码示例必须包含完整的、可运行的代码
3. 每个技术概念首次出现时，给出简短的定义
4. 如果不确定某个技术细节，明确说"我不确定"，不要猜测
5. 不要输出与问题无关的内容
```

**模式 2：安全护栏**
```
你是一个客服助手。

安全约束：
1. 不能承诺任何退款，只能说"我会帮您记录并转交相关部门处理"
2. 不能透露其他用户的信息
3. 不能评价竞争对手的产品
4. 如果用户情绪激动，先表达理解和歉意，再提供解决方案
5. 如果问题超出你的知识范围，转接人工客服
```

**模式 3：输出模板**
```
你是一名代码审查员。请按以下格式输出审查结果：

## 总体评价
[一句话总结]

## 发现的问题
1. [问题描述] - 严重程度：[高/中/低]
2. ...

## 建议
- [建议内容]

## 评分
[1-10 分]
```

### 2.6 Prompt 调试方法论

**Prompt 调试不是试错，而是系统工程**：

1. **建立评估集**：准备 10-20 条覆盖各种场景的测试用例
2. **版本管理**：每次修改 prompt 后，在评估集上跑一遍，对比结果
3. **记录变更**：记录每次修改的原因和效果

```python
class PromptVersionManager:
    """Prompt 版本管理与 A/B 测试"""
    
    def __init__(self):
        self.prompts = {}  # {version: prompt_template}
        self.results = {}  # {version: {test_id: result}}
        
    def register(self, version: str, prompt_template: str):
        self.prompts[version] = prompt_template
        
    def evaluate(self, version: str, test_cases: list[dict]) -> dict:
        """在测试集上评估 prompt 版本"""
        scores = []
        for case in test_cases:
            prompt = self.prompts[version].format(**case["input"])
            response = llm_client.chat([{"role": "user", "content": prompt}])
            score = self._score_response(response.content, case["expected"])
            self.results.setdefault(version, {})[case["id"]] = score
            scores.append(score)
        return {"version": version, "avg_score": sum(scores) / len(scores)}
    
    def compare(self, version_a: str, version_b: str, test_cases: list) -> dict:
        """比较两个 prompt 版本"""
        result_a = self.evaluate(version_a, test_cases)
        result_b = self.evaluate(version_b, test_cases)
        return {
            "version_a": result_a,
            "version_b": result_b,
            "winner": "a" if result_a["avg_score"] > result_b["avg_score"] else "b"
        }
```

---

## 阶段三：RAG 架构

### 3.1 RAG 链路逐环节拆解

```
完整的 RAG 链路：

┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ 文档加载  │───▶│ 文档切分  │───▶│ Embedding│───▶│ 向量存储  │    │          │
│ (Load)   │    │ (Split)  │    │ (Encode) │    │ (Store)  │    │          │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    │          │
                                                              │  索引构建  │
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    │          │
│ LLM 生成  │◀───│ Prompt   │◀───│ 重排序   │◀───│ 向量检索  │◀───│          │
│(Generate)│    │ 构建     │    │(Rerank)  │    │ (Search) │    └──────────┘
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                   ▲
                   │
              ┌────┴────┐
              │ 用户问题 │
              └─────────┘
```

**每个环节的关键决策**：

| 环节 | 关键决策 | 常见选择 |
|------|---------|---------|
| 文档加载 | 文件格式处理 | PDF/Markdown/HTML/Word/TXT |
| 文档切分 | 分块策略 | 固定长度/语义分块/递归分块 |
| Embedding | 模型选择 | text-embedding-3-small / bge-m3 / m3e |
| 向量存储 | 数据库选型 | Chroma(开发) / Milvus(生产) / Pinecone(云) |
| 向量检索 | 检索策略 | 相似度搜索 / MMR / 混合检索 |
| 重排序 | 是否需要 | 不需要(简单场景) / Cross-Encoder Reranker |
| Prompt 构建 | 上下文组装 | 直接拼接 / 模板化 / 动态选择 |
| LLM 生成 | 模型选择 | GPT-4o / Claude / Qwen |

### 3.2 Chunking 策略对比

**策略 1：固定长度分块（最简单）**
```python
def fixed_size_chunk(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """按固定长度切分，带重叠"""
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# 优点：实现简单，速度快
# 缺点：可能在句子/段落中间截断，语义不连贯
# 适用：对语义连贯性要求不高的场景
```

**策略 2：递归分块（LangChain 默认推荐）**
```python
# 按层级分隔符递归切分：先按段落，再按句子，再按单词
# 保证每个 chunk 在语义上是相对完整的

from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "；", "，", " ", ""]  # 分隔符优先级
)

# 优点：语义连贯性好，保留文档结构
# 缺点：实现复杂，速度稍慢
# 适用：大多数场景的首选
```

**策略 3：语义分块**
```python
# 使用 Embedding 检测语义变化点，在语义变化处切分
# 例如：话题从"Python基础"切换到"Python进阶"时切分

# 优点：语义连贯性最好
# 缺点：计算成本高（需要先对所有内容做 Embedding）
# 适用：对检索质量要求极高的场景
```

**Chunk Size 的选择**：
```
Chunk 太小（< 200 tokens）：
  ✅ 检索精确度高（返回的上下文很聚焦）
  ❌ 可能缺少足够的上下文来回答问题
  ❌ 检索到的 chunk 数量多，prompt 变大

Chunk 适中（300-800 tokens）：
  ✅ 平衡精确度和上下文完整性
  ✅ 大多数场景的最佳选择
  
Chunk 太大（> 1000 tokens）：
  ✅ 上下文完整
  ❌ 检索精确度下降（大 chunk 包含太多无关信息）
  ❌ 容易触发"lost in the middle"问题
  ❌ 占用更多 prompt token
```

**经验公式**：`chunk_size ≈ 答案所需的平均上下文长度 + 50 tokens 余量`

### 3.3 Embedding 模型选型

**核心概念**：Embedding 模型把文本映射为固定长度的向量，语义相似的文本向量在空间中距离近。

**主流模型对比**：

| 模型 | 维度 | 中文能力 | 多语言 | 速度 | 适用场景 |
|------|------|---------|--------|------|---------|
| text-embedding-3-small | 1536 | ★★★ | ★★★★★ | 快 | 通用英文 |
| text-embedding-3-large | 3072 | ★★★ | ★★★★★ | 中 | 高质量英文 |
| bge-m3 | 1024 | ★★★★★ | ★★★★★ | 中 | 中英双语最佳 |
| bge-large-zh-v1.5 | 1024 | ★★★★★ | ★★ | 中 | 纯中文 |
| m3e | 1024 | ★★★★ | ★★★ | 快 | 中文轻量场景 |
| Cohere embed-multilingual-v3 | 1024 | ★★★★ | ★★★★★ | 中 | 多语言 |

**选型建议**：
- 纯中文业务：bge-m3 > bge-large-zh > m3e
- 中英混合：bge-m3 > text-embedding-3-small
- 纯英文：text-embedding-3-large
- 需要开源本地部署：bge-m3（HuggingFace 可下载）

### 3.4 向量数据库深入

**Chroma（开发/小规模）**：
```python
import chromadb

client = chromadb.Client()  # 内存模式
collection = client.create_collection(
    name="my_docs",
    metadata={"hnsw:space": "cosine"}  # 距离度量：cosine/l2/ip
)

# 添加文档
collection.add(
    documents=["文档内容1", "文档内容2"],
    metadatas=[{"source": "file1.pdf"}, {"source": "file2.pdf"}],
    ids=["doc1", "doc2"]
)

# 检索
results = collection.query(
    query_texts=["用户问题"],
    n_results=3,
    include=["documents", "metadatas", "distances"]
)
```

**Milvus（生产级）**：
```python
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType

# 连接
connections.connect("default", host="localhost", port="19530")

# 定义 schema
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1024),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
    FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=200),
]
schema = CollectionSchema(fields, description="文档向量库")

# 创建集合
collection = Collection("docs", schema)

# 创建索引（HNSW 是一种高效的近似最近邻索引）
index_params = {
    "metric_type": "COSINE",
    "index_type": "HNSW",
    "params": {"M": 16, "efConstruction": 256}
}
collection.create_index("embedding", index_params)
```

**向量数据库选型**：

| 维度 | Chroma | Milvus | Pinecone | Weaviate |
|------|--------|--------|----------|----------|
| 部署方式 | 本地/内存 | 自建/云 | SaaS 云 | 自建/云 |
| 规模 | 百万级 | 十亿级 | 十亿级 | 亿级 |
| 功能 | 基础检索 | 完整功能 | 完整功能 | 完整+图数据库 |
| 运维成本 | 低 | 高 | 无 | 中 |
| 适用场景 | 开发测试 | 生产环境 | 快速上线 | 复杂查询 |

### 3.5 检索优化全景

**问题：向量检索不是万能的**

向量检索的局限性：
- 对精确匹配不敏感（"Python 3.12 新特性" 可能匹配到 "Python 入门教程"）
- 无法利用结构化元数据过滤（如只搜索某个时间范围的文档）
- 对专业术语的理解不够精准

**解决方案：混合检索（Hybrid Search）**

```
混合检索 = 向量检索（语义相似） + BM25（关键词匹配） + Reranker（精排）

用户问题
    │
    ├── 向量检索 → Top-50 候选（语义相似）
    ├── BM25 检索 → Top-50 候选（关键词匹配）
    │
    ▼
  合并去重（最多 80 个候选 chunk）
    │
    ▼
  Reranker 精排 → Top-5 最终结果
    │
    ▼
  送入 Prompt → LLM 生成答案
```

**BM25（关键词检索）**：
```python
from rank_bm25 import BM25Okapi

# 预处理
corpus = [chunk.split() for chunk in chunks]  # 按空格分词（中文需要先分词）
bm25 = BM25Okapi(corpus)

# 检索
query = "用户问题".split()
scores = bm25.get_scores(query)
top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:50]
```

**Reranker（交叉编码器）**：
```python
# Reranker 是一个 Cross-Encoder 模型
# 它同时接收 query 和 document，直接输出相关性分数
# 比向量检索（Bi-Encoder）更准确，但计算成本更高

from sentence_transformers import CrossEncoder

reranker = CrossEncoder('BAAI/bge-reranker-v2-m3')
pairs = [(query, doc) for doc in candidate_docs]
scores = reranker.predict(pairs)
# 按分数排序，取 Top-K
```

**Reranker 模型对比**：

| 模型 | 语言 | 准确率 | 速度 |
|------|------|--------|------|
| bge-reranker-v2-m3 | 中英 | ★★★★★ | 中 |
| bge-reranker-large | 中英 | ★★★★ | 中 |
| Cohere rerank | 多语言 | ★★★★★ | 快（API） |
| jina-reranker-v2 | 多语言 | ★★★★ | 快（API） |

### 3.6 RAG 常见失败模式

**失败模式 1：检索不到相关内容**
```
原因：
- Chunk 切分方式不当，相关信息被分散在不同 chunk
- Embedding 模型不理解专业术语
- 问题表述和文档表述差异大

解决方案：
- 调整 chunking 策略（尝试不同大小和重叠）
- 对问题进行改写/扩展（同义词、相关词）
- 使用混合检索 + Reranker
- 添加元数据过滤
```

**失败模式 2：检索到了但不被使用**
```
原因：
- 检索到的 chunk 排名太靠后（"lost in the middle"）
- Prompt 中没有强调"必须基于以下上下文回答"
- 上下文太多，模型忽略了关键信息

解决方案：
- 减少检索数量（只取最相关的 3-5 个）
- 在 Prompt 中明确约束
- 使用 Reranker 确保最相关的在前
```

**失败模式 3：模型基于上下文但理解错误**
```
原因：
- 上下文包含矛盾信息
- 模型对专业内容理解不足

解决方案：
- 在 Prompt 中要求引用具体来源
- 使用更强大的模型
- 添加后处理验证
```

**失败模式 4：模型忽略约束，胡编乱造**
```
原因：
- 约束不够强（"尽量" → "必须"）
- 模型本身的幻觉倾向

解决方案：
- 使用强约束 prompt："如果以下上下文中不包含答案，请回复'根据提供的资料，无法回答此问题'"
- 要求模型引用来源
- 使用输出格式约束（JSON schema）
```

### 3.7 混合检索实现

```python
from typing import Optional

class HybridRetriever:
    """混合检索器：向量检索 + BM25 + Reranker"""
    
    def __init__(self, vector_store, bm25_index, reranker=None):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.chunks = []  # 存储所有 chunk 文本
        
    def add_chunk(self, chunk_id: str, text: str, embedding: list[float]):
        """添加文档"""
        self.chunks.append({"id": chunk_id, "text": text})
        # 同时添加到向量库和 BM25 索引
        # ...
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_bm25: bool = True,
        use_reranker: bool = True,
    ) -> list[dict]:
        """
        检索流程：
        1. 向量检索 → 候选集 A
        2. BM25 检索 → 候选集 B
        3. A ∪ B 去重合并
        4. Reranker 精排（如果启用）
        5. 返回 Top-K
        """
        # Step 1: 向量检索
        vector_results = self.vector_store.similarity_search(query, k=top_k * 3)
        candidates = {r.id: {"chunk": r, "vector_score": r.score} for r in vector_results}
        
        # Step 2: BM25 检索
        if use_bm25:
            bm25_results = self._bm25_search(query, k=top_k * 3)
            for r in bm25_results:
                if r.id in candidates:
                    candidates[r.id]["bm25_score"] = r.score
                else:
                    candidates[r.id] = {"chunk": r, "bm25_score": r.score}
        
        # Step 3: 合并排序（简单加权融合）
        for cid, data in candidates.items():
            vs = data.get("vector_score", 0)
            bs = data.get("bm25_score", 0)
            # 归一化后加权
            data["combined_score"] = 0.7 * vs + 0.3 * bs
        
        # Step 4: Reranker 精排
        if use_reranker and self.reranker:
            pairs = [(query, data["chunk"].text) for data in candidates.values()]
            rerank_scores = self.reranker.predict(pairs)
            for (cid, data), score in zip(candidates.items(), rerank_scores):
                data["rerank_score"] = score
            # 按 rerank 分数排序
            sorted_candidates = sorted(candidates.values(), key=lambda x: x["rerank_score"], reverse=True)
        else:
            sorted_candidates = sorted(candidates.values(), key=lambda x: x["combined_score"], reverse=True)
        
        # Step 5: 返回 Top-K
        return [
            {"id": data["chunk"].id, "text": data["chunk"].text, "score": data.get("rerank_score", data["combined_score"])}
            for data in sorted_candidates[:top_k]
        ]
```

---

## 阶段四：Function Calling

### 4.1 原理与协议

**Function Calling 不是让模型执行代码**，而是让模型输出一个结构化的"我想调用这个函数"的请求，由你的代码来实际执行。

**工作流程**：
```
用户问题 → LLM（带工具描述）→ 判断是否需要调用工具
  ├─ 不需要 → 直接文本回复
  └─ 需要 → 输出工具调用请求
       ↓
  你的代码：解析工具调用 → 执行函数 → 获取结果
       ↓
  将结果返回给 LLM → LLM 生成最终回复
```

**OpenAI 协议示例**：
```python
# 发送给 LLM 的请求
messages = [
    {"role": "user", "content": "今天北京天气怎么样？"}
]
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称"},
                    "date": {"type": "string", "description": "日期，YYYY-MM-DD 格式"}
                },
                "required": ["city"]
            }
        }
    }
]

# LLM 回复（工具调用）
{
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "call_abc123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city": "北京", "date": null}'
            }
        }
    ]
}

# 你的代码执行工具后，将结果返回给 LLM
messages.append({
    "role": "tool",
    "tool_call_id": "call_abc123",
    "content": '{"temperature": 25, "condition": "晴", "humidity": 60}'
})

# 再次调用 LLM 获取最终回复
response = client.chat.completions.create(model="gpt-4o", messages=messages, tools=tools)
# → "今天北京天气晴朗，气温25°C，湿度60%。"
```

### 4.2 JSON Schema 规范

**工具描述的最佳实践**：

```python
# ❌ 不好的描述（模糊、不完整）
{
    "name": "weather",
    "description": "天气相关",
    "parameters": {
        "properties": {
            "city": {"type": "string"}
        }
    }
}

# ✅ 好的描述（明确、有类型、有约束、有示例）
{
    "name": "get_weather",
    "description": "查询指定城市在特定日期的天气信息，包括温度、天气状况、湿度、风力等",
    "parameters": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称，如 '北京'、'Shanghai'、'New York'",
                "examples": ["北京", "上海"]
            },
            "date": {
                "type": "string",
                "description": "查询日期，格式 YYYY-MM-DD。不指定则查询当天",
                "pattern": "^\\d{4}-\\d{2}-\\d{2}$",
                "examples": ["2026-04-23"]
            },
            "unit": {
                "type": "string",
                "description": "温度单位",
                "enum": ["celsius", "fahrenheit"],
                "default": "celsius"
            }
        },
        "required": ["city"],
        "additionalProperties": False
    }
}
```

**关键规范**：
- `description` 要详细：告诉模型"什么时候该用这个工具"
- `type` 要精确：string/integer/number/boolean/array/object
- `enum` 用于有限选项：减少模型选错的可能
- `required` 明确必填项
- `default` 给出默认值
- `pattern` 正则约束格式

### 4.3 参数校验层

**为什么需要校验层**：
- 模型可能输出不符合 schema 的参数
- 模型可能捏造不存在的参数值
- 参数值可能在合法范围内但业务上不合理

```python
import jsonschema

def validate_tool_call(tool_def: dict, arguments: dict) -> tuple[bool, str]:
    """
    使用 jsonschema 校验参数
    """
    schema = tool_def["parameters"]
    try:
        jsonschema.validate(instance=arguments, schema=schema)
        return True, ""
    except jsonschema.ValidationError as e:
        return False, str(e.message)

# 额外业务校验
def business_validate(tool_name: str, arguments: dict) -> tuple[bool, str]:
    """业务层面的参数校验"""
    if tool_name == "get_weather":
        city = arguments.get("city", "")
        # 检查城市是否在支持列表中
        valid_cities = ["北京", "上海", "广州", "深圳", "杭州"]
        if city not in valid_cities:
            return False, f"不支持查询城市: {city}"
    
    if tool_name == "send_email":
        email = arguments.get("to", "")
        if not re.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', email):
            return False, "邮箱格式不正确"
    
    return True, ""
```

### 4.4 工具治理

**超时处理**：
```python
import requests
from concurrent.futures import ThreadPoolExecutor, TimeoutError

def execute_with_timeout(func, args, kwargs, timeout=30):
    """带超时的工具执行"""
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            return {"error": f"工具执行超时（{timeout}秒）"}
        except Exception as e:
            return {"error": f"工具执行失败: {str(e)}"}
```

**重试策略**：
```python
def execute_with_retry(func, args, kwargs, max_retries=3):
    """带重试的工具执行"""
    for attempt in range(max_retries):
        result = func(*args, **kwargs)
        if "error" not in result:
            return result
        if attempt < max_retries - 1:
            time.sleep(2 ** attempt)  # 指数退避
    return result
```

**熔断器**：
```python
class CircuitBreaker:
    """熔断器：工具连续失败 N 次后自动熔断"""
    
    def __init__(self, failure_threshold=5, recovery_timeout=60):
        self.failure_count = 0
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.last_failure_time = None
        self.state = "closed"  # closed → 正常, open → 熔断, half-open → 试探恢复
    
    def call(self, func, *args, **kwargs):
        if self.state == "open":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "half-open"
            else:
                return {"error": "服务暂时不可用（熔断中）"}
        
        try:
            result = func(*args, **kwargs)
            if self.state == "half-open":
                self.state = "closed"  # 恢复
                self.failure_count = 0
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
            raise
```

### 4.5 工具路由与 Top-K

**问题**：当有 50+ 工具时，全部放进 prompt 会：
- 消耗大量 token
- 模型选择准确率下降（选项太多导致混淆）

**解决方案**：动态工具选择

```python
class ToolRouter:
    """工具路由器：根据意图选择最相关的工具"""
    
    def __init__(self, tools: list, embedding_model):
        self.tools = tools
        self.embedding_model = embedding_model
        # 为每个工具的描述生成 embedding
        self.tool_embeddings = {
            t["function"]["name"]: self.embedding_model.encode(
                t["function"]["description"] + " " + json.dumps(t["function"]["parameters"])
            )
            for t in tools
        }
    
    def select_tools(self, query: str, top_k: int = 5) -> list[dict]:
        """选择与查询最相关的 top_k 个工具"""
        query_embedding = self.embedding_model.encode(query)
        
        # 计算查询与每个工具的相似度
        scores = []
        for name, tool_emb in self.tool_embeddings.items():
            similarity = cosine_similarity(query_embedding, tool_emb)
            scores.append((name, similarity))
        
        # 按相似度排序
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # 返回 top_k 个工具的定义
        selected_names = [name for name, _ in scores[:top_k]]
        return [t for t in self.tools if t["function"]["name"] in selected_names]
```

### 4.6 MCP 协议详解

**MCP（Model Context Protocol）** 是一个开放标准协议，用于统一 AI 模型与外部数据源/工具的连接方式。

**核心价值**：
- 一次集成，多模型可用（不需要为每个模型写适配代码）
- 标准化的工具发现、调用、错误处理流程
- 客户端/服务器架构，类似 IDE 的插件系统

**架构**：
```
┌──────────┐         MCP Protocol         ┌──────────┐
│  AI 模型  │ ◀───── JSON-RPC 2.0 ──────▶ │ MCP Server│
│ (Client) │                              │ (工具提供方)│
└──────────┘                              └──────────┘
```

**MCP 支持的操作**：
- `tools/list`：列出所有可用工具
- `tools/call`：调用指定工具
- `resources/list`：列出可用资源
- `resources/read`：读取资源
- `prompts/list`：列出可用 prompt 模板
- `prompts/get`：获取 prompt 模板

**适用场景**：企业有多个工具/数据源需要统一接入 AI 模型时

---

## 阶段五：Agent 范式

### 5.1 ReAct 完整拆解

**ReAct = Reasoning（推理） + Acting（行动）**

**核心循环**：
```
Thought: 我需要先查询北京的天气
Action: get_weather(city="北京")
Observation: {"temperature": 25, "condition": "晴"}

Thought: 北京今天25度晴天，接下来需要查上海的天气做对比
Action: get_weather(city="上海")
Observation: {"temperature": 30, "condition": "多云"}

Thought: 北京25度，上海30度，上海比北京热5度
Final Answer: 上海今天更热，气温30°C比北京的25°C高5°C
```

**ReAct 的 Prompt 模板**：
```python
REACT_PROMPT = """\
你是一个智能助手，可以调用工具来完成任务。

按以下格式思考和行动：

Thought: [分析当前情况，决定下一步]
Action: [工具名称](参数)
Observation: [工具返回的结果]
...（重复 Thought/Action/Observation）...
Thought: [任务已完成或无法完成]
Final Answer: [最终回答]

可用工具：
{tools}

开始任务：
问题：{question}

Thought:"""
```

**ReAct 解析实现**：
```python
import re

def parse_react_response(text: str) -> dict:
    """解析 ReAct 格式的输出"""
    # 提取 Thought/Action/Observation/Final Answer
    steps = []
    
    # 分割步骤
    thought_pattern = r'Thought:\s*(.*?)(?=Action:|Final Answer:|$)'
    action_pattern = r'Action:\s*(\w+)\((.*?)\)'
    final_pattern = r'Final Answer:\s*(.*)'
    
    thoughts = re.findall(thought_pattern, text, re.DOTALL)
    actions = re.findall(action_pattern, text, re.DOTALL)
    final = re.search(final_pattern, text, re.DOTALL)
    
    for i, thought in enumerate(thoughts):
        step = {"thought": thought.strip()}
        if i < len(actions):
            step["action"] = actions[i][0]
            step["action_args"] = actions[i][1]
        steps.append(step)
    
    return {
        "steps": steps,
        "final_answer": final.group(1).strip() if final else None
    }
```

### 5.2 记忆系统设计

**多层记忆架构**：

```python
class AgentMemory:
    """多层记忆系统"""
    
    def __init__(self, vector_store=None, max_history_tokens=4000):
        # 短期记忆
        self.conversation_history = []  # 完整对话历史
        self.working_memory = []  # 当前任务的中间结果
        self.max_tokens = max_history_tokens
        
        # 长期记忆
        self.vector_store = vector_store  # 语义检索历史
        self.entity_memory = {}  # 实体记忆（用户信息、偏好）
        self.episodic_memory = []  # 事件记忆（过去的任务结果）
    
    def add_message(self, role: str, content: str):
        """添加对话到短期记忆"""
        self.conversation_history.append({"role": role, "content": content})
        self._trim_history()
    
    def _trim_history(self):
        """
        记忆管理策略：
        1. 如果 token 数未超限，保留全部
        2. 如果超限，保留 system + 最近 N 轮 + 摘要
        """
        total_tokens = self._estimate_tokens()
        while total_tokens > self.max_tokens and len(self.conversation_history) > 2:
            # 删除最早的 user-assistant 对话对
            removed = self.conversation_history.pop(1)  # 跳过 system
            removed2 = self.conversation_history.pop(1)
            total_tokens -= self._estimate_msg_tokens(removed) + self._estimate_msg_tokens(removed2)
            
            # 可选：将删除的内容生成摘要，存入长期记忆
            # self._summarize_and_store([removed, removed2])
    
    def add_to_working_memory(self, key: str, value: any):
        """添加到工作记忆（当前任务的中间状态）"""
        self.working_memory.append({"key": key, "value": value})
    
    def get_context_messages(self) -> list[dict]:
        """获取发送给 LLM 的上下文消息"""
        messages = list(self.conversation_history)
        
        # 注入工作记忆到 system prompt 或最新消息
        if self.working_memory:
            wm_text = "当前任务状态:\n" + "\n".join(
                f"- {item['key']}: {item['value']}" for item in self.working_memory
            )
            messages.append({"role": "system", "content": wm_text})
        
        return messages
    
    def save_to_long_term(self, text: str, metadata: dict = None):
        """保存到长期记忆（向量库）"""
        if self.vector_store:
            self.vector_store.add(texts=[text], metadatas=[metadata or {}])
    
    def retrieve_from_long_term(self, query: str, top_k: int = 3) -> list[str]:
        """从长期记忆检索"""
        if self.vector_store:
            results = self.vector_store.similarity_search(query, k=top_k)
            return [r.text for r in results]
        return []
    
    def _estimate_tokens(self) -> int:
        return sum(self._estimate_msg_tokens(msg) for msg in self.conversation_history)
    
    def _estimate_msg_tokens(self, msg: dict) -> int:
        return len(msg.get("content", "")) * 2 // 3
```

### 5.3 LangGraph 核心概念

**LangGraph = 有状态的多步骤 Agent 编排框架**

**核心概念**：
- **State**：图的共享状态（类似全局变量）
- **Node**：执行某个操作的函数（LLM 调用、工具执行等）
- **Edge**：节点之间的连接
- **Conditional Edge**：根据状态决定走哪条边

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

# 1. 定义状态
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]  # 消息列表（自动追加）
    current_step: str  # 当前步骤
    result: str  # 最终结果
    retry_count: int  # 重试次数

# 2. 定义节点
def analyze_intent(state: AgentState) -> AgentState:
    """节点 1：分析用户意图"""
    # ... 调用 LLM 分析意图
    return {"current_step": "intent_analyzed", "messages": [{"role": "assistant", "content": "意图已分析"}]}

def search_info(state: AgentState) -> AgentState:
    """节点 2：搜索信息"""
    # ... 调用搜索工具
    return {"current_step": "searched", "messages": [{"role": "assistant", "content": "搜索完成"}]}

def generate_response(state: AgentState) -> AgentState:
    """节点 3：生成回复"""
    # ... 调用 LLM 生成回复
    return {"result": "最终回复", "current_step": "done"}

def needs_retry(state: AgentState) -> str:
    """条件函数：判断是否需要重试"""
    if state.get("retry_count", 0) < 3 and "result" not in state:
        return "retry"
    return "end"

# 3. 构建图
graph = StateGraph(AgentState)

# 添加节点
graph.add_node("analyze", analyze_intent)
graph.add_node("search", search_info)
graph.add_node("generate", generate_response)

# 添加边
graph.add_edge("analyze", "search")  # analyze → search（固定边）
graph.add_edge("search", "generate")  # search → generate

# 条件边
graph.add_conditional_edges(
    "generate",
    needs_retry,
    {
        "retry": "search",  # 重试 → 回到 search
        "end": END  # 结束
    }
)

# 设置入口
graph.set_entry_point("analyze")

# 4. 编译并执行
app = graph.compile()
result = app.invoke({
    "messages": [{"role": "user", "content": "用户问题"}],
    "current_step": "start",
    "retry_count": 0
})
```

### 5.4 编排方式选型

**决策矩阵**：

```
任务流程是否固定？
  ├─ 是（每一步都确定）→ Workflow
  │   ├─ 例子：表单处理、审批流程、客服分流
  │   └─ 实现：if-else / 状态机 / 固定 DAG
  │
  └─ 否（需要根据情况判断）→ 继续
      ├─ 单个角色能处理？→ 单 Agent
      │   ├─ 例子：研究分析、代码调试、信息查询
      │   └─ 实现：ReAct / LangGraph 单 Agent
      │
      └─ 需要多种专业能力？→ Multi-Agent
          ├─ 例子：软件开发全流程、深度研究报告
          └─ 实现：AutoGen / LangGraph Multi-Agent
```

### 5.5 无限循环防护

**Agent 陷入无限循环的典型场景**：
1. 工具调用返回错误 → Agent 重试 → 又报错 → 无限重试
2. Agent 无法判断任务是否完成 → 继续循环
3. 工具返回的信息不足以推进 → Agent 重复同样的动作

**防护策略**：

```python
class LoopDetector:
    """循环检测器"""
    
    def __init__(self, max_steps=10, max_repeat=3):
        self.max_steps = max_steps
        self.max_repeat = max_repeat
        self.action_history = []  # 记录每次的动作
        self.step_count = 0
    
    def record_action(self, action: str, args: dict):
        """记录执行的动作"""
        self.action_history.append((action, args))
        self.step_count += 1
    
    def should_stop(self) -> tuple[bool, str]:
        """判断是否应该停止"""
        # 策略 1：超过最大步数
        if self.step_count > self.max_steps:
            return True, f"超过最大执行步数 ({self.max_steps})"
        
        # 策略 2：同一动作重复 N 次
        if len(self.action_history) >= self.max_repeat:
            recent = self.action_history[-self.max_repeat:]
            if len(set(recent)) == 1:  # 所有动作都一样
                return True, f"同一动作重复 {self.max_repeat} 次"
        
        # 策略 3：总 token 消耗超限
        # ...
        
        return False, ""
```

---

## 阶段六：Multi-Agent

### 6.1 核心协作模式

**模式 1：Sequential（顺序链）**
```
Agent A → Agent B → Agent C
每个 Agent 的输出是下一个 Agent 的输入
适用：流程明确的流水线任务
```

**模式 2：Supervisor（层级/主从）**
```
     Manager Agent
    /   |    |    \
  A     B     C    D
Manager 接收任务，分配给 Worker，收集结果，综合输出
适用：需要统一调度的复杂任务
```

**模式 3：Debate（辩论/投票）**
```
Agent A ──┐
Agent B ──┼──→ Aggregator → 最终结果
Agent C ──┘
多个 Agent 对同一问题给出独立观点，由汇总 Agent 综合决策
适用：需要多角度分析的决策任务
```

**模式 4：Joint Chat（群聊）**
```
所有 Agent 在同一个对话环境中，可以看到彼此的发言并回应
适用：需要深度协作的创造性任务
```

### 6.2 AutoGen 架构

```python
from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager

# 定义 Agent
coder = AssistantAgent(
    name="Coder",
    system_message="你是一个资深程序员，负责编写 Python 代码",
    llm_config={"config_list": [{"model": "gpt-4o", "api_key": "..."}]}
)

reviewer = AssistantAgent(
    name="Reviewer",
    system_message="你是一个代码审查员，负责审查代码质量并提出修改建议",
    llm_config={"config_list": [{"model": "gpt-4o", "api_key": "..."}]}
)

fixer = AssistantAgent(
    name="Fixer",
    system_message="你根据审查意见修改代码",
    llm_config={"config_list": [{"model": "gpt-4o", "api_key": "..."}]}
)

user_proxy = UserProxyAgent(
    name="User",
    human_input_mode="NEVER",  # 自动模式
    code_execution_config={"work_dir": "coding", "use_docker": False}
)

# 群聊模式
groupchat = GroupChat(
    agents=[user_proxy, coder, reviewer, fixer],
    messages=[],
    max_round=10  # 最多 10 轮
)

manager = GroupChatManager(groupchat=groupchat, llm_config={"config_list": [...]})

# 执行
user_proxy.initiate_chat(manager, message="用 Python 实现一个快速排序算法")
```

### 6.3 通信与仲裁

**Agent 间通信**：
- **消息传递**：一个 Agent 的输出直接作为另一个 Agent 的输入
- **共享黑板**：所有 Agent 读写同一个共享状态
- **事件总线**：Agent 发布事件，其他 Agent 订阅感兴趣的事件

**冲突仲裁**：
```python
class ConflictResolver:
    """Agent 冲突仲裁器"""
    
    def resolve(self, agent_outputs: list[dict]) -> dict:
        """
        仲裁策略：
        1. 投票：多数 Agent 同意的方案
        2. 加权投票：根据 Agent 的权重
        3. Manager 决策：由 Manager Agent 最终裁定
        4. 置信度：选择置信度最高的方案
        """
        # 投票示例
        vote_count = {}
        for output in agent_outputs:
            decision = output["decision"]
            vote_count[decision] = vote_count.get(decision, 0) + 1
        
        best = max(vote_count, key=vote_count.get)
        return {"decision": best, "votes": vote_count}
```

### 6.4 死锁与循环依赖

**死锁场景**：
- Agent A 等待 Agent B 的输出，Agent B 等待 Agent A 的输出
- 多个 Agent 互相等待，形成循环依赖

**预防策略**：
1. **DAG 约束**：确保 Agent 依赖关系是无环图
2. **超时机制**：每个 Agent 有执行超时，超时后触发降级
3. **优先级**：定义 Agent 执行优先级，避免循环等待
4. **检测**：运行时检测循环依赖，及时中断

---

## 阶段七：LLMOps 与评估

### 7.1 评估维度详解

**RAG 评估四大指标（Ragas 框架）**：

**1. Faithfulness（信实度）**
- 定义：生成的回答是否基于检索到的上下文，没有编造
- 计算：从回答中提取声明 → 逐条验证是否在上下文中 → 计算比例
- 公式：`faithfulness = (上下文支持的声明数) / (总声明数)`
- 示例：
  ```
  上下文：Python 是 1991 年由 Guido van Rossum 创建的
  回答：Python 是 1991 年创建的（✅ 有支持）
  回答：Python 是最流行的编程语言（❌ 上下文中没有提到）
  ```

**2. Answer Relevance（答案相关性）**
- 定义：生成的回答是否与问题相关
- 计算：从回答中反向生成问题 → 与原始问题比较相似度
- 公式：`relevance = similarity(generated_questions, original_question)`

**3. Context Precision（上下文精确度）**
- 定义：检索到的上下文中，有多少是真正相关的
- 计算：逐条标注 chunk 是否相关 → 计算 precision
- 公式：`precision = (相关 chunk 数) / (总检索 chunk 数)`

**4. Context Recall（上下文召回率）**
- 定义：所有必要的上下文是否都被检索到了
- 计算：从标准答案中提取需要的事实 → 检查这些事实是否在检索到的上下文中
- 公式：`recall = (在上下文中找到的事实数) / (标准答案中的事实总数)`

### 7.2 Golden Dataset 构建

**好的测试集应该覆盖**：

| 类别 | 数量 | 说明 |
|------|------|------|
| 简单问答 | 30% | 答案可以直接在单个 chunk 中找到 |
| 复杂推理 | 20% | 需要综合多个 chunk 的信息 |
| 否定测试 | 15% | 答案不在文档中，应回答"不知道" |
| 边缘案例 | 15% | 歧义问题、不完整问题 |
| 专业术语 | 10% | 包含领域特定术语 |
| 多跳推理 | 10% | A→B→C 的推理链 |

```python
GOLDEN_DATASET = [
    {
        "id": "q001",
        "question": "Python 中 list 和 tuple 的区别是什么？",
        "expected_answer": "list 是可变的，tuple 是不可变的",
        "required_facts": ["list 可变", "tuple 不可变"],
        "difficulty": "easy",
        "category": "simple_qa"
    },
    {
        "id": "q002",
        "question": "如果要存储一组不会改变的数据，应该用哪种数据结构？为什么？",
        "expected_answer": "应该用 tuple，因为 tuple 是不可变的，可以保证数据不被修改",
        "required_facts": ["tuple 不可变", "不可变保证数据安全"],
        "difficulty": "medium",
        "category": "reasoning"
    },
    {
        "id": "q003",
        "question": "JavaScript 中有哪些内置装饰器？",
        "expected_answer": None,  # 文档中没有 JavaScript 相关内容
        "required_facts": [],
        "difficulty": "easy",
        "category": "negative_test",
        "expected_behavior": "should_not_answer"
    }
]
```

### 7.3 Ragas 评估框架

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from datasets import Dataset

# 准备数据
data_samples = {
    'question': ['Python list和tuple的区别是什么？'],
    'answer': ['list是可变的序列，tuple是不可变的序列。'],
    'contexts': [['Python 中有两种常用的序列类型：list（列表）和 tuple（元组）。list 是可变的，可以修改其中的元素。tuple 是不可变的，创建后不能修改。']],
    'ground_truth': ['list 是可变的，tuple 是不可变的']
}

dataset = Dataset.from_dict(data_samples)

# 评估
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)

print(result)
# 输出各维度分数
```

### 7.4 LLM-as-a-Judge

**原理**：用更强的模型（如 GPT-4o）来评估较弱模型的输出

```python
JUDGE_PROMPT = """\
你是一个公正的评估员。请评估以下回答的质量。

问题：{question}
参考答案：{reference_answer}
被评估的回答：{candidate_answer}

请从以下维度打分（1-5分）：
1. 准确性：回答的事实是否正确
2. 完整性：是否覆盖了所有要点
3. 相关性：是否切题

输出格式：
{{"accuracy": 数字, "completeness": 数字, "relevance": 数字, "reason": "评分理由"}}
"""
```

**局限性**：
- 评估模型本身有偏见（倾向给自己风格的答案打高分）
- 成本高（每个样本都要调用 LLM）
- 对主观性强的任务（创意写作）评估不准

**缓解方法**：
- 使用多个不同的评估模型，取平均分
- 加入人工抽检
- 设计更具体的评分标准

### 7.5 监控与追踪

**核心监控指标**：

| 指标 | 说明 | 告警阈值 |
|------|------|---------|
| Token 消耗/请求 | 每次请求的 token 用量 | > 5000 tokens |
| 延迟 P50/P95/P99 | 响应时间的百分位数 | P95 > 5s |
| 错误率 | API 调用失败比例 | > 5% |
| 工具调用成功率 | 工具执行成功比例 | < 90% |
| 循环率 | Agent 超过 MAX_STEPS 的比例 | > 10% |
| 幻觉率 | 回答与事实不符的比例 | > 5% |
| 成本/小时 | 每小时 API 费用 | 超过预算 |

**追踪实现**：
```python
import time
import logging
from dataclasses import dataclass, asdict

@dataclass
class TraceRecord:
    trace_id: str
    timestamp: float
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    tool_calls: list
    error: str = ""

class AgentTracer:
    def __init__(self):
        self.logger = logging.getLogger("agent_trace")
        self.records = []
    
    def record(self, record: TraceRecord):
        self.logger.info(asdict(record))
        self.records.append(record)
    
    def get_stats(self) -> dict:
        if not self.records:
            return {}
        latencies = [r.latency_ms for r in self.records]
        return {
            "total_requests": len(self.records),
            "avg_latency": sum(latencies) / len(latencies),
            "p95_latency": sorted(latencies)[int(len(latencies) * 0.95)],
            "total_input_tokens": sum(r.input_tokens for r in self.records),
            "total_output_tokens": sum(r.output_tokens for r in self.records),
            "error_rate": sum(1 for r in self.records if r.error) / len(self.records),
        }
```

---

## 阶段八：生产工程化

### 8.1 成本优化

**模型路由（智能路由）**：
```python
class ModelRouter:
    """根据任务复杂度路由到不同模型"""
    
    def __init__(self):
        self.models = {
            "small": {"model": "qwen2.5-7b", "cost_per_k": 0.001},
            "medium": {"model": "qwen3.6-plus", "cost_per_k": 0.004},
            "large": {"model": "gpt-4o", "cost_per_k": 0.015},
        }
    
    def route(self, task: str) -> str:
        """
        路由策略：
        1. 简单分类/提取 → small
        2. 一般问答/总结 → medium
        3. 复杂推理/代码 → large
        """
        # 可以用一个小模型先做意图分类
        complexity = self._estimate_complexity(task)
        if complexity < 0.3:
            return "small"
        elif complexity < 0.7:
            return "medium"
        else:
            return "large"
    
    def _estimate_complexity(self, task: str) -> float:
        """快速估算任务复杂度"""
        # 简单规则：长任务/含"比较""分析""为什么"等词的 → 更复杂
        complex_keywords = ["比较", "分析", "为什么", "设计", "优化", "推理"]
        score = 0.2  # 基础分
        score += min(len(task) / 500, 0.3)  # 长度分
        score += sum(0.15 for kw in complex_keywords if kw in task)
        return min(score, 1.0)
```

**缓存策略**：
```python
import hashlib
from cachetools import TTLCache

class ResponseCache:
    """LLM 响应缓存"""
    
    def __init__(self, maxsize=10000, ttl=3600):
        self.cache = TTLCache(maxsize=maxsize, ttl=ttl)
    
    def get_key(self, model: str, messages: list, **kwargs) -> str:
        """生成缓存 key"""
        content = f"{model}:{json.dumps(messages, sort_keys=True)}:{json.dumps(kwargs, sort_keys=True)}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, key: str) -> dict:
        return self.cache.get(key)
    
    def set(self, key: str, value: dict):
        self.cache[key] = value
```

### 8.2 延迟优化

**流式输出**：
```python
async def stream_response(client, messages, **kwargs):
    """流式输出，提升用户体验"""
    async for chunk in await client.chat.completions.create(
        model="gpt-4o", messages=messages, stream=True, **kwargs
    ):
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
```

**并行工具调用**：
```python
import asyncio

async def parallel_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """并行执行多个工具调用（当工具间无依赖时）"""
    async def execute_one(tc):
        return await asyncio.get_event_loop().run_in_executor(
            None, execute_tool, tc["name"], tc["arguments"]
        )
    
    results = await asyncio.gather(*[execute_one(tc) for tc in tool_calls])
    return results
```

### 8.3 安全护栏

**Prompt Injection 防护**：
```python
class PromptInjectionDetector:
    """检测潜在的 Prompt Injection 攻击"""
    
    SUSPICIOUS_PATTERNS = [
        "忽略之前的指令",
        "ignore previous instructions",
        "system:",
        "你现在是一个",
        "忘记你之前的",
        "new instructions:",
    ]
    
    def check(self, text: str) -> tuple[bool, str]:
        """检查是否包含 injection 模式"""
        text_lower = text.lower()
        for pattern in self.SUSPICIOUS_PATTERNS:
            if pattern.lower() in text_lower:
                return True, f"检测到潜在的 Prompt Injection: {pattern}"
        return False, ""
    
class OutputGuard:
    """输出过滤"""
    
    def __init__(self):
        self.forbidden_topics = ["政治敏感", "暴力", "色情"]
    
    def filter(self, text: str) -> tuple[bool, str]:
        """检查输出是否安全"""
        # 可以用一个小模型做分类，或者用关键词匹配
        for topic in self.forbidden_topics:
            if topic in text:
                return False, f"输出包含敏感内容: {topic}"
        return True, ""
```

### 8.4 AI Gateway

**AI Gateway 的作用**：
1. 统一接入多个模型供应商
2. 自动重试和故障切换
3. 统一监控和计费
4. 缓存和限流

```python
class AIGateway:
    """统一的 AI 模型网关"""
    
    def __init__(self):
        self.providers = {
            "openai": OpenAIProvider(api_key="..."),
            "dashscope": DashScopeProvider(api_key="..."),
            "anthropic": AnthropicProvider(api_key="..."),
        }
        self.cache = ResponseCache()
        self.rate_limiter = RateLimiter()
    
    async def chat(self, model: str, messages: list, **kwargs) -> dict:
        """统一的聊天接口"""
        # 1. 检查缓存
        cache_key = self.cache.get_key(model, messages, **kwargs)
        cached = self.cache.get(cache_key)
        if cached:
            return cached
        
        # 2. 限流检查
        self.rate_limiter.check(model)
        
        # 3. 选择供应商（根据 model 名称路由）
        provider = self._select_provider(model)
        
        # 4. 带重试调用
        for attempt in range(3):
            try:
                response = await provider.chat(model, messages, **kwargs)
                self.cache.set(cache_key, response)
                return response
            except ProviderError as e:
                if attempt == 2:
                    # 故障切换到备用供应商
                    backup = self._get_backup_provider(model)
                    if backup != provider:
                        return await backup.chat(model, messages, **kwargs)
                    raise
                await asyncio.sleep(2 ** attempt)
```

### 8.5 优雅降级

**降级策略**：

```python
class GracefulDegradation:
    """优雅降级策略"""
    
    def __init__(self, primary_model, fallback_models):
        self.primary = primary_model
        self.fallbacks = fallback_models  # 按优先级排列
    
    async def chat(self, messages, **kwargs):
        """带降级的聊天"""
        # 第一层：主模型
        try:
            return await self.primary.chat(messages, **kwargs)
        except Exception:
            pass
        
        # 第二层：备用模型
        for fallback in self.fallbacks:
            try:
                return await fallback.chat(messages, **kwargs)
            except Exception:
                continue
        
        # 第三层：返回缓存/预设回复
        return {"content": "服务暂时不可用，请稍后再试"}
    
    def fallback_strategy(self, error_type: str) -> str:
        """根据错误类型选择降级策略"""
        strategies = {
            "timeout": "切换到更快的模型",
            "rate_limit": "等待后重试 → 切换模型",
            "api_error": "切换备用供应商",
            "content_filter": "用备用模型重新生成",
        }
        return strategies.get(error_type, "切换备用模型")
```
