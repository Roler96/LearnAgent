# AI Agent 开发速查手册

> 一页纸备忘，日常开发时快速查阅。

---

## 🔑 API 调用模板

```python
from openai import OpenAI
import os

client = OpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url="https://api.xxx.com/v1"
)

# 基础对话
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "系统指令"},
        {"role": "user", "content": "用户消息"}
    ],
    temperature=0.7,
    max_tokens=500,
)
reply = response.choices[0].message.content
```

## 📝 Prompt 万能模板

```
# 角色
你是一个{角色}

# 任务
{要做什么}

# 背景
{上下文信息}

# 输入
{具体数据}

# 输出格式
{期望的输出格式}

# 约束
1. {约束1}
2. {约束2}
3. 如果信息不足，填 null，不要编造
```

## 🔧 Function Calling 工具定义模板

```python
{
    "type": "function",
    "function": {
        "name": "工具名",
        "description": "详细描述：什么时候用、做什么、不做什么",
        "parameters": {
            "type": "object",
            "properties": {
                "参数名": {
                    "type": "string",
                    "description": "参数说明",
                    "enum": ["可选值1", "可选值2"]  # 如果有限选项
                }
            },
            "required": ["必填参数"]
        }
    }
}
```

## 🧠 ReAct Agent 核心循环

```python
for step in range(MAX_STEPS):
    # 1. 让 AI 思考 + 决定行动
    response = llm(messages, tools=tools)
    
    if response 需要调用工具:
        # 2. 执行工具
        result = execute_tool(tool_name, args)
        # 3. 把结果返回给 AI
        messages.append(result)
    else:
        # 4. AI 给出最终答案
        return response.content

# 超过 MAX_STEPS → 失败
```

## 📚 RAG 五步法

```
1. 加载文档 → 2. 切分(chunk) → 3. Embedding → 4. 存入向量库 → 5. 检索+生成

# Chunk 推荐设置
chunk_size = 300-500
chunk_overlap = 50

# Embedding 选型
中文: bge-m3 > bge-large-zh
英文: text-embedding-3-small
```

## 🎯 参数速查表

| 参数 | 场景 | 推荐值 |
|------|------|--------|
| temperature | 结构化输出（JSON） | 0.0-0.3 |
| temperature | 一般问答 | 0.5-0.7 |
| temperature | 创意写作 | 0.8-1.0 |
| max_tokens | 简单回答 | 200-500 |
| max_tokens | 详细回答 | 1000-2000 |
| max_tokens | 长文档生成 | 2000-4000 |
| top_k (RAG) | 简单问题 | 2-3 |
| top_k (RAG) | 复杂问题 | 3-5 |
| MAX_STEPS (Agent) | 简单任务 | 5 |
| MAX_STEPS (Agent) | 复杂任务 | 10-15 |

## 🐛 常见错误速查

| 错误 | 一句话解决 |
|------|-----------|
| `ModuleNotFoundError` | `pip install xxx` 或激活虚拟环境 |
| `AuthenticationError` | 检查 API Key |
| `RateLimitError` | 指数退避重试：`sleep(2 ** attempt)` |
| JSON 解析失败 | 提取 ```json...``` 代码块再解析 |
| Agent 无限循环 | 设置 MAX_STEPS |
| RAG 回答不准确 | 检查 chunking + 混合检索 |
| 工具不调用 | 工具描述要详细 |

## 🏗️ 架构决策速查

| 场景 | 选型 |
|------|------|
| 开发/小规模向量库 | Chroma |
| 生产级向量库 | Milvus |
| 向量搜索 | 混合检索（向量 + BM25 + Reranker） |
| 简单流程 | Workflow（if-else / 状态机） |
| 灵活判断 | 单 Agent（ReAct） |
| 多种专业协作 | Multi-Agent |
| 工具太多（>20） | Top-K 语义筛选 |
| 成本控制 | 模型路由（简单→小模型，复杂→大模型） |

## 📊 评估指标速查

| 指标 | 含义 | 及格线 |
|------|------|--------|
| Faithfulness | 回答是否基于事实，无编造 | > 0.8 |
| Answer Relevance | 回答是否切题 | > 0.85 |
| Context Precision | 检索到的上下文有多少相关 | > 0.7 |
| Context Recall | 必要信息是否都检索到了 | > 0.8 |

## 📚 模型选型速查

| 需求 | 推荐模型 |
|------|---------|
| 最强通用能力 | GPT-4o / Claude 3.5 Sonnet |
| 最强推理 | o1 / o3 |
| 中文最佳 | Qwen（通义千问） |
| 性价比最高 | DeepSeek |
| 本地部署 | Qwen2.5-7B / LLaMA-3-8B |
| Embedding（中文） | bge-m3 |
| Embedding（英文） | text-embedding-3-small |
| Reranker（中文） | bge-reranker-v2-m3 |
