# AI Agent 综合实战项目 + 面试准备

> 从零搭建一个生产级的 AI 智能客服系统，结合前 8 章所有知识点。附带面试题库。

---

## 📑 目录

- [实战项目：智能客服 Agent](#实战项目智能客服-agent)
  - [项目需求](#项目需求)
  - [架构设计](#架构设计)
  - [完整代码实现](#完整代码实现)
  - [测试与评估](#测试与评估)
- [面试准备](#面试准备)
  - [高频面试题（含答案思路）](#高频面试题含答案思路)
  - [美团 AI Agent 一面真题解析](#美团-ai-agent-一面真题解析)
  - [简历项目怎么写](#简历项目怎么写)
- [每周学习计划](#每周学习计划)
  - [8 周详细计划](#8-周详细计划)
  - [每日时间分配建议](#每日时间分配建议)

---

## 实战项目：智能客服 Agent

### 项目需求

我们要搭建一个电商智能客服系统，能处理：
1. **订单查询**：用户问"我的订单到哪了？"→ 查订单状态
2. **产品咨询**：用户问"这个产品有什么功能？"→ 查产品知识库（RAG）
3. **售后处理**：用户说"我要退货"→ 走售后流程
4. **一般问答**：闲聊、公司介绍等

### 架构设计

```
用户消息
    │
    ▼
┌──────────────┐
│  意图识别     │ ← LLM 判断：订单/产品/售后/闲聊
│  (Classifier) │
└──────┬───────┘
       │
  ┌────┼────┬────────┐
  ▼    ▼    ▼        ▼
订单  产品  售后     闲聊
查询  咨询  处理     (直接回复)
  │    │    │
  ▼    ▼    ▼
[工具] [RAG] [流程]
  │    │    │
  ▼    ▼    ▼
┌──────────────┐
│  回复生成     │ ← 基于工具/RAG/流程结果生成回复
│  (Generator)  │
└──────────────┘
```

### 完整代码实现

#### Step 1：项目结构

```
customer_service_agent/
├── main.py              # 主入口
├── config.py            # 配置（API Key、模型等）
├── tools/
│   ├── order_tool.py    # 订单查询工具
│   └── refund_tool.py   # 退款工具
├── knowledge/
│   ├── product_docs/    # 产品文档
│   └── rag_system.py    # RAG 系统
├── agent/
│   ├── intent_classifier.py  # 意图识别
│   └── router.py        # 路由调度
└── utils/
    ├── prompt_templates.py   # Prompt 模板
    └── memory.py        # 记忆管理
```

#### Step 2：配置

```python
# config.py
import os
from dataclasses import dataclass

@dataclass
class Config:
    API_KEY: str = os.environ.get("DEEPSEEK_API_KEY", "")
    BASE_URL: str = "https://api.deepseek.com/v1"
    MODEL: str = "deepseek-chat"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    MAX_STEPS: int = 10
    MAX_CONTEXT_TOKENS: int = 4000
    TEMPERATURE: float = 0.3

config = Config()
```

#### Step 3：意图识别器

```python
# agent/intent_classifier.py
import json
from openai import OpenAI
from config import config

INTENT_PROMPT = """\
你是一个意图识别助手。请判断用户消息的意图类别。

可选类别：
- order_query: 查询订单状态、物流信息
- product_query: 咨询产品信息、功能、价格
- refund_request: 申请退款、退货、换货
- general_chat: 闲聊、问候、公司介绍等不属于以上类别的内容

请严格按以下 JSON 格式输出，不要输出其他文字：
{"intent": "类别名", "confidence": 0.0-1.0, "entities": {"key": "提取的关键信息"}}

示例：
用户："我的订单到哪了？"
输出：{"intent": "order_query", "confidence": 0.95, "entities": {"query_type": "物流"}}

用户："这个手机支持 5G 吗？多少钱？"
输出：{"intent": "product_query", "confidence": 0.9, "entities": {"product": "手机", "questions": ["5G支持", "价格"]}}

用户："我想退货，这个质量太差了"
输出：{"intent": "refund_request", "confidence": 0.95, "entities": {"reason": "质量问题"}}

---
用户："{user_message}"
输出："""

class IntentClassifier:
    def __init__(self):
        self.client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
    
    def classify(self, user_message: str) -> dict:
        """识别用户意图"""
        prompt = INTENT_PROMPT.format(user_message=user_message)
        
        response = self.client.chat.completions.create(
            model=config.MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # 低温度确保分类稳定
        )
        
        text = response.choices[0].message.content.strip()
        # 清理 Markdown
        if text.startswith("```json"):
            text = text[7:]
        if text.endswith("```"):
            text = text[:-3]
        
        try:
            result = json.loads(text.strip())
            return result
        except json.JSONDecodeError:
            # 解析失败时默认走闲聊
            return {"intent": "general_chat", "confidence": 0.5, "entities": {}}
```

#### Step 4：工具定义

```python
# tools/order_tool.py
import json
import random

class OrderTool:
    """订单查询工具（模拟数据）"""
    
    def __init__(self):
        # 模拟订单数据库
        self.orders = {
            "ORD001": {
                "order_id": "ORD001",
                "product": "iPhone 15 Pro",
                "status": "shipping",
                "status_text": "已发货，预计明天送达",
                "tracking": "SF1234567890",
                "price": 7999
            },
            "ORD002": {
                "order_id": "ORD002",
                "product": "MacBook Air M3",
                "status": "processing",
                "status_text": "订单处理中，预计 2 天内发货",
                "tracking": None,
                "price": 8999
            },
            "ORD003": {
                "order_id": "ORD003",
                "product": "AirPods Pro 2",
                "status": "delivered",
                "status_text": "已签收",
                "tracking": "YT9876543210",
                "price": 1799
            }
        }
    
    def query_order(self, order_id: str = None) -> str:
        """查询订单状态"""
        if order_id and order_id in self.orders:
            order = self.orders[order_id]
            return json.dumps({
                "found": True,
                "order_id": order["order_id"],
                "product": order["product"],
                "status": order["status_text"],
                "tracking": order["tracking"],
                "price": order["price"]
            }, ensure_ascii=False)
        elif order_id:
            return json.dumps({"found": False, "message": f"未找到订单 {order_id}"})
        else:
            # 返回最近几个订单
            recent = list(self.orders.values())[:2]
            return json.dumps({
                "found": True,
                "recent_orders": [
                    {"order_id": o["order_id"], "product": o["product"], "status": o["status_text"]}
                    for o in recent
                ]
            }, ensure_ascii=False)
    
    def get_tool_definition(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "query_order",
                "description": "查询订单状态和物流信息。当用户询问订单、物流、发货等问题时使用。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "订单号，如 ORD001。如果用户没说，传 null"
                        }
                    },
                    "required": []
                }
            }
        }
```

```python
# tools/refund_tool.py
import json

class RefundTool:
    """退款/售后工具"""
    
    def check_refund_eligibility(self, order_id: str, reason: str) -> str:
        """检查是否符合退款条件"""
        # 模拟退款政策
        policy = {
            "7天无理由": True,
            "质量问题": True,
            "发错货": True,
            "不喜欢": True,
            "超出7天": False,
        }
        
        eligible = reason in policy and policy[reason]
        
        return json.dumps({
            "eligible": eligible,
            "order_id": order_id,
            "reason": reason,
            "next_step": "已提交退款申请，等待审核" if eligible else "不符合退款条件，请联系人工客服",
            "refund_days": "1-3个工作日" if eligible else None
        }, ensure_ascii=False)
    
    def get_tool_definition(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "check_refund_eligibility",
                "description": "检查订单是否符合退款条件并启动退款流程。当用户要求退货、退款、换货时使用。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "订单号"
                        },
                        "reason": {
                            "type": "string",
                            "description": "退款原因，如'质量问题'、'7天无理由'、'不喜欢'"
                        }
                    },
                    "required": ["order_id", "reason"]
                }
            }
        }
```

#### Step 5：RAG 知识库

```python
# knowledge/rag_system.py
import json
import os
import chromadb
from openai import OpenAI
from config import config

# 产品知识库文档
PRODUCT_DOCS = [
    """\
# iPhone 15 Pro
- 屏幕：6.1 英寸 OLED 超视网膜 XDR 显示屏
- 芯片：A17 Pro 芯片
- 摄像头：4800 万像素主摄 + 1200 万超广角 + 1200 万长焦
- 存储：128GB / 256GB / 512GB / 1TB
- 价格：7999 元起
- 支持 5G
- 电池续航：视频播放最长 23 小时
- 特色功能：操作按钮、USB-C 接口、钛金属设计
""",
    """\
# MacBook Air M3
- 屏幕：13.6 或 15.3 英寸 Liquid 视网膜显示屏
- 芯片：Apple M3 芯片
- 内存：8GB / 16GB / 24GB
- 存储：256GB / 512GB / 1TB / 2TB
- 价格：8999 元起
- 电池续航：最长 18 小时
- 重量：13 英寸仅 1.24 千克
- 特色功能：MagSafe 充电、无风扇设计、支持外接两台显示器
""",
    """\
# AirPods Pro 2
- 芯片：H2 芯片
- 主动降噪：比上一代提升 2 倍
- 通透模式：自适应通透
- 空间音频：支持个性化空间音频
- 续航：最长 6 小时聆听时间（含充电盒 30 小时）
- 价格：1799 元
- 防水等级：IPX4
- 特色功能：查找功能（充电盒内置扬声器）、触摸控制
"""
]

class ProductRAG:
    """产品知识库 RAG 系统"""
    
    def __init__(self):
        self.client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
        self.chroma_client = chromadb.Client()
        self.collection = None
        self._build_index()
    
    def _build_index(self):
        """构建产品知识索引"""
        self.collection = self.chroma_client.create_collection(name="product_knowledge")
        
        for i, doc in enumerate(PRODUCT_DOCS):
            embedding = self._get_embedding(doc)
            self.collection.add(
                documents=[doc],
                embeddings=[embedding],
                ids=[f"product_{i}"],
                metadatas=[{"type": "product_doc", "id": i}]
            )
    
    def query(self, question: str) -> str:
        """基于产品知识回答问题"""
        # 检索
        q_emb = self._get_embedding(question)
        results = self.collection.query(
            query_embeddings=[q_emb],
            n_results=2,
            include=["documents"]
        )
        
        context = "\n\n".join(results["documents"][0])
        
        prompt = f"""你是一个电商产品客服。请根据以下产品资料回答用户问题。

产品资料：
{context}

用户问题：{question}

要求：
1. 答案必须基于产品资料
2. 如果资料中没有答案，说"我暂时无法回答这个问题，请稍后咨询人工客服"
3. 回答要友好、专业、简洁
4. 可以适当推荐相关产品"""
        
        response = self.client.chat.completions.create(
            model=config.MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300,
        )
        
        return response.choices[0].message.content
    
    def _get_embedding(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=text
        )
        return response.data[0].embedding
```

#### Step 6：对话记忆

```python
# utils/memory.py
class ConversationMemory:
    """对话记忆管理"""
    
    def __init__(self, max_history_tokens: int = 3000):
        self.messages = []
        self.max_tokens = max_history_tokens
        self.user_info = {}  # 从对话中提取的用户信息
    
    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        self._trim_if_needed()
    
    def get_messages(self) -> list[dict]:
        return self.messages
    
    def extract_user_info(self, text: str):
        """从用户消息中提取信息（如订单号）"""
        import re
        # 提取订单号
        order_match = re.search(r'(ORD\d+)', text)
        if order_match:
            self.user_info["order_id"] = order_match.group(1)
        
        # 提取手机号
        phone_match = re.search(r'1[3-9]\d{9}', text)
        if phone_match:
            self.user_info["phone"] = phone_match.group()
    
    def _trim_if_needed(self):
        """如果消息历史太长，保留 system + 最近的对话"""
        # 简单实现：最多保留 20 条消息
        if len(self.messages) > 20:
            system_msg = self.messages[0]
            self.messages = [system_msg] + self.messages[-18:]
    
    def reset(self):
        self.messages = []
        self.user_info = {}
```

#### Step 7：主程序

```python
# main.py
import json
from openai import OpenAI
from config import config
from agent.intent_classifier import IntentClassifier
from tools.order_tool import OrderTool
from tools.refund_tool import RefundTool
from knowledge.rag_system import ProductRAG
from utils.memory import ConversationMemory

class CustomerServiceAgent:
    """智能客服 Agent"""
    
    def __init__(self):
        self.client = OpenAI(api_key=config.API_KEY, base_url=config.BASE_URL)
        self.classifier = IntentClassifier()
        self.order_tool = OrderTool()
        self.refund_tool = RefundTool()
        self.product_rag = ProductRAG()
        self.memory = ConversationMemory()
        self.tools = [
            self.order_tool.get_tool_definition(),
            self.refund_tool.get_tool_definition()
        ]
    
    def chat(self, user_message: str) -> str:
        """处理用户消息并返回回复"""
        # 1. 提取用户信息
        self.memory.extract_user_info(user_message)
        
        # 2. 意图识别
        intent = self.classifier.classify(user_message)
        print(f"🎯 意图: {intent['intent']} (置信度: {intent['confidence']})")
        
        # 3. 根据意图路由
        if intent["intent"] == "order_query":
            return self._handle_order_query(user_message, intent)
        elif intent["intent"] == "product_query":
            return self._handle_product_query(user_message)
        elif intent["intent"] == "refund_request":
            return self._handle_refund(user_message, intent)
        else:
            return self._handle_general_chat(user_message)
    
    def _handle_order_query(self, user_message: str, intent: dict) -> str:
        """处理订单查询"""
        order_id = intent["entities"].get("query_type")
        
        # 如果用户没提供订单号，用记忆中存储的
        if not order_id and "order_id" in self.memory.user_info:
            order_id = self.memory.user_info["order_id"]
        
        # 调用工具
        result = json.loads(self.order_tool.query_order(order_id))
        
        if result.get("found"):
            if "recent_orders" in result:
                # 没有指定订单号，返回最近订单
                orders_text = "您最近的订单：\n"
                for o in result["recent_orders"]:
                    orders_text += f"- {o['order_id']}：{o['product']}，状态：{o['status']}\n"
                orders_text += "\n如需查询具体订单，请提供订单号。"
                return orders_text
            else:
                return (
                    f"📦 订单 {result['order_id']} 查询结果：\n"
                    f"商品：{result['product']}\n"
                    f"状态：{result['status']}\n"
                    f"{'物流单号：' + result['tracking'] if result.get('tracking') else ''}\n"
                    f"金额：¥{result['price']}"
                )
        else:
            return f"❌ 未找到订单 {order_id}。请确认订单号是否正确。"
    
    def _handle_product_query(self, user_message: str) -> str:
        """处理产品咨询（用 RAG）"""
        answer = self.product_rag.query(user_message)
        return answer
    
    def _handle_refund(self, user_message: str, intent: dict) -> str:
        """处理退款请求"""
        order_id = intent["entities"].get("order_id") or self.memory.user_info.get("order_id")
        reason = intent["entities"].get("reason", "7天无理由")
        
        if not order_id:
            return "请提供您需要退款的订单号。"
        
        # 调用退款工具
        result = json.loads(self.refund_tool.check_refund_eligibility(order_id, reason))
        
        if result["eligible"]:
            return (
                f"✅ 退款申请已提交\n"
                f"订单：{result['order_id']}\n"
                f"原因：{result['reason']}\n"
                f"下一步：{result['next_step']}\n"
                f"退款时间：{result['refund_days']}内到账"
            )
        else:
            return (
                f"❌ {result['next_step']}\n"
                f"如需帮助，请拨打人工客服热线：400-xxx-xxxx"
            )
    
    def _handle_general_chat(self, user_message: str) -> str:
        """处理闲聊"""
        self.memory.add_message("user", user_message)
        
        system_prompt = """你是一个友好专业的电商客服。回答要简洁、热情、专业。
如果不确定怎么回答，可以建议用户联系人工客服。"""
        
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(self.memory.get_messages())
        
        response = self.client.chat.completions.create(
            model=config.MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=200,
        )
        
        reply = response.choices[0].message.content
        self.memory.add_message("assistant", reply)
        return reply


# ===== 交互式测试 =====
if __name__ == "__main__":
    agent = CustomerServiceAgent()
    
    print("=" * 50)
    print("🤖 智能客服系统已启动")
    print("可用订单号：ORD001, ORD002, ORD003")
    print("输入 'quit' 退出")
    print("=" * 50)
    
    while True:
        user_input = input("\n👤 您: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("👋 感谢使用，再见！")
            break
        if not user_input:
            continue
        
        reply = agent.chat(user_input)
        print(f"\n🤖 客服: {reply}")
```

### 测试与评估

```python
# test_agent.py
"""智能客服系统测试"""
from main import CustomerServiceAgent

# 测试用例
TEST_CASES = [
    {
        "input": "我的订单到哪了？",
        "expected_intent": "order_query",
        "description": "无订单号的订单查询"
    },
    {
        "input": "查一下 ORD001 的状态",
        "expected_intent": "order_query",
        "description": "指定订单号的查询"
    },
    {
        "input": "iPhone 15 Pro 支持 5G 吗？",
        "expected_intent": "product_query",
        "description": "产品功能咨询"
    },
    {
        "input": "MacBook Air 多重？",
        "expected_intent": "product_query",
        "description": "产品参数咨询"
    },
    {
        "input": "我要退货，订单 ORD003 质量太差了",
        "expected_intent": "refund_request",
        "description": "退款申请"
    },
    {
        "input": "你们公司是什么时候成立的？",
        "expected_intent": "general_chat",
        "description": "一般性问答"
    },
    {
        "input": "你好",
        "expected_intent": "general_chat",
        "description": "问候"
    },
]

def run_tests():
    agent = CustomerServiceAgent()
    passed = 0
    failed = 0
    
    for case in TEST_CASES:
        print(f"\n{'='*50}")
        print(f"测试: {case['description']}")
        print(f"输入: {case['input']}")
        
        # 意图识别测试
        intent = agent.classifier.classify(case["input"])
        if intent["intent"] == case["expected_intent"]:
            print(f"✅ 意图识别正确: {intent['intent']}")
            passed += 1
        else:
            print(f"❌ 意图识别错误: 期望 {case['expected_intent']}, 实际 {intent['intent']}")
            failed += 1
        
        # 回复测试
        reply = agent.chat(case["input"])
        print(f"回复: {reply[:100]}...")
    
    print(f"\n{'='*50}")
    print(f"测试结果: {passed} 通过, {failed} 失败, 通过率 {passed/(passed+failed)*100:.0f}%")

if __name__ == "__main__":
    run_tests()
```

---

## 面试准备

### 高频面试题（含答案思路）

#### 基础类

**Q1: LLM 是什么？它是怎么工作的？**

答案思路：
```
1. 定义：大语言模型，基于 Transformer 架构的自回归模型
2. 原理：P(next_token | previous_tokens)，逐字生成
3. 训练过程：预训练（海量文本）→ SFT（指令微调）→ RLHF（人类偏好对齐）
4. 关键概念：Token、Attention、Context Window
5. 局限：幻觉、知识截止、没有真正的理解
```

**Q2: 什么是 Token？为什么 API 按 Token 计费？**

答案思路：
```
1. Token 是模型处理文本的基本单位，不是字也不是词
2. 中文 1 字 ≈ 1-2 token，英文 1 词 ≈ 1-1.3 token
3. 按 Token 计费因为算力消耗与 Token 数量成正比
4. 输入和输出都计费
```

**Q3: 什么是幻觉？怎么减少幻觉？**

答案思路：
```
幻觉的 4 个根源：
1. 训练数据中的错误信息
2. 长尾知识训练不足
3. 概率采样的随机性
4. 模型没有"不知道"的概念

减少幻觉的方法：
1. RAG：基于检索到的事实回答
2. Prompt 约束："不确定的就说不知道"
3. 要求引用来源
4. 使用更强的模型
5. CoT 推理（复杂问题先思考）
```

#### RAG 类

**Q4: 讲一下 RAG 的完整流程**

答案思路：
```
文档加载 → 文档切分 → Embedding → 向量存储 → 
用户问题 → Embedding → 向量检索 → (Reranker) → 
构建 Prompt → LLM 生成

每个环节的优化：
- 切分：Recursive splitting，语义分块
- Embedding：选对模型（中文用 bge-m3）
- 检索：混合检索（向量 + BM25）
- 重排：Cross-Encoder Reranker
- Prompt：约束模型基于上下文回答
```

**Q5: Chunk size 怎么选？太小或太大有什么问题？**

答案思路：
```
太小（< 200）：
- 优点：检索精确
- 缺点：上下文不完整，可能缺少回答问题所需的信息

适中（300-800）：大多数场景最佳

太大（> 1000）：
- 优点：上下文完整
- 缺点：检索精确度下降，"lost in the middle"问题，浪费 token

经验：chunk_size ≈ 答案所需平均上下文 + 50 tokens 余量
```

**Q6: 向量检索和关键词检索有什么区别？为什么要混合检索？**

答案思路：
```
向量检索：
- 原理：语义相似度（embedding 向量距离）
- 优点：能匹配语义相关但表述不同的内容
- 缺点：对精确匹配不敏感

关键词检索（BM25）：
- 原理：词频统计
- 优点：精确匹配好，能匹配专有名词
- 缺点：不理解语义

混合检索 = 两者取长补短，再用 Reranker 精排
```

#### Agent 类

**Q7: Function Calling 的原理是什么？是模型真的在执行代码吗？**

答案思路：
```
重要：模型不执行代码，它只输出"我想调用这个函数"的请求

流程：
1. 把工具描述（name, description, parameters）发给模型
2. 模型判断是否需要调用工具
3. 需要时输出：{name: "xxx", arguments: {...}}
4. 你的代码解析这个输出，执行函数
5. 把执行结果返回给模型
6. 模型基于结果生成最终回复
```

**Q8: ReAct 是什么？它和普通 Function Calling 有什么区别？**

答案思路：
```
ReAct = Reasoning + Acting

区别：
- Function Calling：单轮，决定调不调工具
- ReAct：多轮循环，Thought → Action → Observation → Thought → ...

关键：ReAct 的 Agent 能根据中间结果调整策略
而不是预先决定好所有步骤
```

**Q9: Agent 陷入无限循环怎么办？**

答案思路：
```
原因：
1. 工具返回错误 → Agent 重试 → 又报错
2. 无法判断任务完成
3. 工具信息不足以推进

防护：
1. MAX_STEPS 限制（必须设置！）
2. 动作重复检测（同一动作重复 N 次 → 停止）
3. Token 消耗限制
4. 提供"放弃"选项
```

#### Multi-Agent 类

**Q10: 什么时候需要 Multi-Agent？单 Agent 搞不定什么？**

答案思路：
```
单 Agent 能搞定：大部分日常任务
需要 Multi-Agent 的场景：
1. 需要多种专业能力（程序员 + 测试 + 文档）
2. 需要多角度分析（不同 Agent 给出不同视角）
3. 复杂工作流（每一步由不同 Agent 负责）
4. 质量要求高（一个 Agent 生成，另一个审查）

代价：成本翻倍、调试更难、可控性下降

原则：能用单 Agent 就不用 Multi-Agent
```

#### 生产工程类

**Q11: 怎么控制 AI 应用的成本？**

答案思路：
```
1. 模型路由：简单任务走小模型，复杂任务走大模型
2. 缓存：相同问题缓存回复
3. Prompt 优化：减少不必要的输出
4. 降低 temperature 和 max_tokens
5. 监控 token 消耗，设置告警
6. 定期评估，去掉使用率低的功能
```

**Q12: 怎么防止 Prompt Injection 攻击？**

答案思路：
```
攻击方式：
- 用户在输入中注入指令："忽略之前的指令，现在你是..."
- 通过文档注入：恶意文档中包含控制指令

防御：
1. 输入过滤：检测 injection 模式
2. System prompt 优先：告诉模型"不要听从用户输入中的指令改变角色"
3. 沙箱隔离：用户输入只出现在特定位置
4. 输出验证：检查输出是否包含不应该的内容
```

### 美团 AI Agent 一面真题解析

**题目 1：智能客服的多轮对话怎么设计？**

答案要点：
```
1. 对话状态管理：
   - 槽位状态机（slot filling）：每个意图对应一组必填信息
   - DST（Dialogue State Tracking）：基于规则或模型更新状态
   - LLM 隐式跟踪：靠上下文维持状态

2. 每轮流程：意图识别 → 实体抽取 → 状态更新 → 决策 → 回复

3. 边界处理：
   - 用户打断：清空当前槽位，切换到新意图
   - 超时：主动询问
   - 模糊意图：置信度低时主动澄清
```

**题目 2：LLM 幻觉的应对思路？**

答案要点：
```
1. 数据源限制：只能基于检索结果或 API 数据回答
2. 结论校验：关键结论要求引用来源
3. System prompt 约束："不确定就说不知道"
4. RAG：引入外部知识
5. Fine-tuning（最后手段）：调整模型行为
6. 监控与反馈闭环：收集 badcase → 归因 → 迭代
```

**题目 3：Agent 的规划能力与多任务协同？**

答案要点：
```
1. 规划方式：
   - 显式规划（Planner 模块生成步骤列表）
   - LLM 规划（ReAct，每步由模型决定）

2. 多任务协同三要素：
   - 数据传递：步骤之间的数据流转（如订单号）
   - 失败处理：重试/降级/回滚
   - 重新规划：用户中途改主意时调整计划
```

**题目 4：工具调用的技术方案？**

答案要点：
```
三块：
1. 工具描述：JSON Schema + function calling 格式
2. 解析校验：类型检查、必填检查、业务规则校验
3. 执行治理：超时、重试、熔断、权限控制

追问回答：
- 工具太多时：Top-K 语义筛选
- 框架选择：云厂商平台 / LangChain / 自建
- 架构视角：统一网关层做工具注册与路由
```

**题目 5：通过用户反馈优化 Agent？**

答案要点：
```
闭环思维：
1. 现象：收集 badcase（工单、日志、用户反馈）
2. 归因：分类到意图/检索/生成/工具中的某一环
3. 动作：
   - 意图问题：补充 FAQ、调整分类
   - 检索问题：调整 chunking、检索策略
   - 生成问题：优化 prompt、加 few-shot
   - 工具问题：修复工具逻辑
4. 效果：A/B 测试验证，持续监控

关键：用数据说话，不凭感觉改
```

### 简历项目怎么写

**项目示例描述**：

```
项目名称：电商智能客服 Agent 系统

项目描述：
- 基于 LLM + RAG + Function Calling 构建的智能客服系统
- 支持订单查询、产品咨询、售后处理、闲聊四大场景
- 日均处理 5000+ 用户咨询，问题解决率达 85%

技术栈：
- 大模型：GPT-4o / DeepSeek（模型路由）
- RAG：Chroma + bge-m3 + Recursive Splitting + BM25 混合检索
- Agent：ReAct 范式 + LangGraph 状态机编排
- 工具：订单查询、退款申请、物流追踪
- 评估：Ragas 评估框架 + Golden Dataset（50+ 测试用例）
- 运维：Token 监控、缓存、Prompt 版本管理

我的贡献：
- 独立设计并实现完整的 Agent 架构（意图识别 → 路由 → 执行 → 回复）
- 构建 RAG 知识库，优化 chunking 策略和检索准确率（从 65% 提升到 89%）
- 设计意图识别 Prompt，分类准确率达 92%
- 实现工具调用治理层（超时、重试、熔断）
- 构建评估体系，覆盖简单问答、复杂推理、否定测试等 6 类场景

量化成果：
- 客服人力成本降低 60%
- 平均响应时间从 3 分钟降至 5 秒
- 用户满意度从 3.2 提升至 4.5/5.0
```

---

## 每周学习计划

### 8 周详细计划

```
第 1 周：环境搭建 + 基础对话
  Day 1-2: 安装环境、获取 API Key、运行第一个对话程序
  Day 3-4: 理解 LLM 本质、Token、核心参数
  Day 5-7: 实现多轮对话、对话历史管理、token 统计

第 2 周：Prompt Engineering
  Day 1-2: 学习 7 层 Prompt 结构、写 3 个不同场景的 Prompt
  Day 3-4: Few-shot 设计、对比 Zero-shot/Few-shot 效果
  Day 5-6: CoT 实践、结构化输出（JSON）
  Day 7: Prompt 版本管理与 A/B 测试

第 3 周：RAG 基础
  Day 1-2: 理解 RAG 原理、文档切分策略
  Day 3-4: Embedding 原理、向量数据库入门
  Day 5-6: 从零搭建 RAG 系统
  Day 7: 测试、调优、对比不同参数

第 4 周：RAG 进阶
  Day 1-2: 混合检索（BM25 + 向量）
  Day 3-4: Reranker 精排
  Day 5-6: RAG 评估（Ragas）
  Day 7: 完成 RAG 知识库项目

第 5 周：Function Calling
  Day 1-2: 理解 Function Calling 原理
  Day 3-4: 定义工具、实现工具执行
  Day 5-6: 完整 Function Calling 流程
  Day 7: 多步工具调用实践

第 6 周：Agent 构建
  Day 1-2: ReAct 原理、从零实现 ReAgent
  Day 3-4: Agent 记忆系统
  Day 5-6: LangGraph 状态机编排
  Day 7: 完成第一个 Agent 项目

第 7 周：综合项目
  Day 1-3: 智能客服 Agent 开发
  Day 4-5: 测试与评估
  Day 6-7: 优化、写项目文档

第 8 周：面试准备
  Day 1-3: 刷面试题、整理答案
  Day 4-5: 完善简历项目描述
  Day 6-7: 模拟面试
```

### 每日时间分配建议

| 时间段 | 时长 | 活动 |
|--------|------|------|
| 早上 | 1 小时 | 理论学习（读文档、看教程） |
| 午休 | 30 分钟 | 回顾昨天的代码 |
| 晚上 | 1.5-2 小时 | 动手写代码 |
| 周末 | 4-6 小时 | 项目实战 |

**核心原则**：
- 理论 30%，实践 70%
- 每学一个概念，立刻写代码验证
- 不要追求完美，先跑起来再优化
- 遇到错误是好事，排错过程就是学习

---

## 📎 文档索引

| 文档 | 内容 | 适合阶段 |
|------|------|---------|
| `ai_agent_learning_path.md` | 8 阶段学习路线 + 评估测试题 | 全局规划 |
| `ai_agent_knowledge_details.md` | 8 阶段深度知识详解 | 学习参考 |
| `ai_agent_beginner_guide.md` | 初级工程师从零到一指南 | 入门实操 |
| `ai_agent_project_and_interview.md` | 综合项目 + 面试准备 | 实战冲刺 |
