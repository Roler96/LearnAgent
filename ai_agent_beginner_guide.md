# AI Agent 开发 — 初级工程师完全指南

> 从零开始，假设你只会 Python，其他都不懂。每一步都有代码、有解释、有排错。

---

## 📑 目录

- [第 0 章：预备知识检查](#第-0-章预备知识检查)
- [第 1 章：环境搭建（跟着做，30 分钟搞定）](#第-1-章环境搭建)
- [第 2 章：你的第一个 AI 对话程序](#第-2-章你的第一个-ai-对话程序)
- [第 3 章：Prompt 工程实战](#第-3-章prompt-工程实战)
- [第 4 章：RAG 从零到一](#第-4-章rag-从零到一)
- [第 5 章：让 AI 学会使用工具](#第-5-章让-ai-学会使用工具)
- [第 6 章：构建你的第一个 Agent](#第-6-章构建你的第一个-agent)
- [第 7 章：常见错误排查手册](#第-7-章常见错误排查手册)
- [附录 A：术语表](#附录-a术语表)
- [附录 B：练习题参考答案](#附录-b练习题参考答案)
- [附录 C：推荐学习资源](#附录-c推荐学习资源)

---

## 第 0 章：预备知识检查

在开始之前，请确认你了解以下概念。如果某个不熟悉，后面会有简单解释。

### ✅ 必须会的

| 概念 | 你会吗？ | 如果不会怎么办 |
|------|---------|--------------|
| Python 基础语法（变量、函数、类、字典） | □ | 先花 2 小时过一遍 Python 基础 |
| 使用 pip 安装 Python 包 | □ | 第 1 章会教你 |
| 理解 JSON 格式 | □ | 下面有 1 分钟速成 |
| 知道什么是 API | □ | 下面有简单解释 |
| 会用 VS Code 或 PyCharm 写代码 | □ | 随便一个编辑器都行 |

### ❓ 不需要提前懂的（本教程会教）

- LLM / GPT / 大模型 → 第 2 章解释
- Token / Embedding → 第 2 章解释
- Prompt / System Prompt → 第 3 章解释
- RAG / 向量数据库 → 第 4 章解释
- Agent / Function Calling → 第 5-6 章解释

### 📖 1 分钟速成

#### JSON 是什么？
JSON 就是一种数据格式，长这样：
```json
{
  "name": "张三",
  "age": 25,
  "skills": ["Python", "Java"],
  "is_student": false
}
```
- `{}` 表示对象（字典）
- `[]` 表示数组（列表）
- `"key": value` 是键值对
- 值可以是：字符串、数字、布尔值、数组、对象、null

在 Python 中：
```python
import json

# Python 字典 → JSON 字符串
data = {"name": "张三", "age": 25}
json_str = json.dumps(data)  # '{"name": "张三", "age": 25}'

# JSON 字符串 → Python 字典
parsed = json.loads(json_str)  # {"name": "张三", "age": 25}
```

#### API 是什么？
API 就是一个"接口"，你的程序可以通过网络请求调用别人的服务。

**类比**：你去餐厅点菜。
- 你（你的程序）→ 服务员（API）→ 厨房（服务器）→ 菜（返回的数据）
- 你不需要知道厨房怎么做菜，只需要通过服务员点单

调用 API 的代码长这样：
```python
import requests

# 向一个天气 API 发请求
response = requests.get("https://api.weather.com/city/beijing")
data = response.json()  # 把返回的 JSON 解析成 Python 字典
print(data["temperature"])  # 25
```

---

## 第 1 章：环境搭建（跟着做，30 分钟搞定）

### 1.1 安装 Python

**检查是否已安装**：
```bash
python3 --version
# 或
python --version
```
需要 Python 3.10 或更高版本。如果版本太低，去 [python.org](https://www.python.org/downloads/) 下载安装。

### 1.2 创建项目目录和虚拟环境

```bash
# 1. 创建项目目录
mkdir ai-agent-learning
cd ai-agent-learning

# 2. 创建虚拟环境（隔离依赖，不影响系统 Python）
python3 -m venv venv

# 3. 激活虚拟环境
# Mac/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# 激活后，命令行前面会显示 (venv)
```

### 1.3 安装必要的库

```bash
pip install openai          # OpenAI / 兼容 OpenAI 接口的模型
pip install requests        # HTTP 请求
pip install langchain       # AI 应用框架（选装，后面用）
pip install langchain-openai
pip install chromadb        # 向量数据库（第 4 章用）
pip install tiktoken        # Token 计算
pip install jsonschema      # JSON Schema 校验
```

### 1.4 获取 API Key

你需要一个大模型的 API Key 才能运行代码。以下是几个选择：

| 服务商 | 免费额度 | 注册地址 | 备注 |
|--------|---------|---------|------|
| DeepSeek | 有新用户赠送额度 | platform.deepseek.com | 中文好，便宜 |
| 阿里百炼 | 有免费额度 | bailian.console.aliyun.com | 中文最佳 |
| SiliconFlow | 有免费额度 | cloud.siliconflow.cn | 多种模型可选 |
| OpenAI | 无免费额度（需付费） | platform.openai.com | 最强但最贵 |

**以 DeepSeek 为例**：
1. 注册 [platform.deepseek.com](https://platform.deepseek.com)
2. 进入"API Keys"页面
3. 点击"创建 API Key"
4. 复制 Key（只显示一次，保存好！）

### 1.5 设置环境变量

**方法 1（推荐）：创建 `.env` 文件**
```bash
# 在项目根目录创建 .env 文件
echo 'DEEPSEEK_API_KEY=sk-your-key-here' > .env
echo 'BASE_URL=https://api.deepseek.com/v1' >> .env
```

**方法 2：直接在代码中设置**
```python
import os
os.environ["DEEPSEEK_API_KEY"] = "sk-your-key-here"
```

### 1.6 验证环境

```python
# 创建文件 test_env.py
from openai import OpenAI
import os

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "你好，请说'环境配置成功！'"}]
)

print(response.choices[0].message.content)
# 如果输出"环境配置成功！"，说明一切正常 ✅
```

运行：
```bash
python test_env.py
```

### 🐛 常见问题

**Q: `ModuleNotFoundError: No module named 'openai'`**
- A: 没装库或没激活虚拟环境。先运行 `source venv/bin/activate`，再 `pip install openai`

**Q: `AuthenticationError` 或 `401 Unauthorized`**
- A: API Key 不正确。检查 `.env` 中的 Key 是否正确复制，是否有多余空格

**Q: `ConnectionError` 或超时**
- A: 网络问题。如果你在大陆，可能需要代理。或者换一个国内的服务商（阿里百炼、SiliconFlow）

---

## 第 2 章：你的第一个 AI 对话程序

### 2.1 理解大模型（用最简单的话）

想象大模型是一个**读过几乎所有互联网文本的超级学霸**。

你给它一句话的前半部分，它就能**猜**出后半部分。它不是"思考"后回答，而是根据它读过的所有东西，计算出下一个最可能出现的字是什么。

**关键认知**：
- ✅ 它很博学，因为它"读"过海量数据
- ❌ 它没有真正的"理解"，它只是在预测下一个字
- ❌ 它可能"编造"答案（幻觉），因为预测出来的东西听起来合理但不一定是事实
- ✅ 你可以通过"提问的方式"（Prompt）来引导它给出更好的回答

### 2.2 最简单的对话程序

```python
from openai import OpenAI
import os

# 创建客户端
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

# 发送一条消息
response = client.chat.completions.create(
    model="deepseek-chat",          # 模型名称
    messages=[
        {"role": "user", "content": "用一句话解释什么是人工智能"}
    ],
    temperature=0.7,                # 创造性：0=最确定，1=最有创意
    max_tokens=200,                 # 最多生成 200 个 token
)

# 获取回复
print(response.choices[0].message.content)
```

**运行结果示例**：
```
人工智能是让机器模拟人类智能的技术，通过学习、推理和决策来完成通常需要人类智慧才能完成的任务。
```

### 2.3 理解 `messages` 参数

`messages` 是对话历史，是一个列表，每个元素代表一轮对话：

```python
messages = [
    {"role": "system", "content": "你是一个乐于助人的助手"},   # 系统指令
    {"role": "user", "content": "你好"},                        # 用户说的
    {"role": "assistant", "content": "你好！有什么可以帮你的？"}, # AI 回复的
    {"role": "user", "content": "Python 是什么？"},              # 用户继续问
]
```

三种角色：
- **system**：给 AI 设定角色和行为准则（AI 不会回复 system 消息）
- **user**：用户说的话
- **assistant**：AI 说的话

### 2.4 实现多轮对话

```python
class ChatBot:
    """一个简单的对话机器人"""
    
    def __init__(self, system_prompt="你是一个乐于助人的助手"):
        self.client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com/v1"
        )
        # 初始化对话历史
        self.messages = [{"role": "system", "content": system_prompt}]
    
    def chat(self, user_input: str) -> str:
        """和用户对话一轮"""
        # 1. 把用户的话加入对话历史
        self.messages.append({"role": "user", "content": user_input})
        
        # 2. 发送给 AI
        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=self.messages,
            temperature=0.7,
            max_tokens=500,
        )
        
        # 3. 获取 AI 的回复
        ai_reply = response.choices[0].message.content
        
        # 4. 把 AI 的回复也加入对话历史
        self.messages.append({"role": "assistant", "content": ai_reply})
        
        return ai_reply
    
    def reset(self):
        """重置对话"""
        self.messages = [self.messages[0]]  # 只保留 system prompt


# ===== 使用示例 =====
bot = ChatBot(system_prompt="你是一个编程助手，用简单易懂的语言回答问题")

print(bot.chat("Python 中 list 和 tuple 有什么区别？"))
# AI 会回答区别...

print(bot.chat("那什么时候该用 tuple？"))
# AI 记得上下文，会结合之前的对话回答
```

### 2.5 关键参数详解

| 参数 | 作用 | 推荐值 | 类比 |
|------|------|--------|------|
| `model` | 选择哪个模型 | `deepseek-chat` / `gpt-4o` | 选哪个学霸 |
| `temperature` | 回答的随机性 | 0.3-0.7 | 温度越高越"放飞自我" |
| `max_tokens` | 最多生成多少字 | 500-2000 | 限制回答长度 |
| `top_p` | 采样策略 | 0.9 | 和 temperature 配合使用 |
| `messages` | 对话历史 | 必填 | 上下文 |

### 2.6 练习题

**练习 1**：创建一个 ChatBot，system prompt 设定为"你是一个美食家，回答问题时要引用具体的菜品和烹饪技巧"。然后问它："推荐一道适合新手做的中国菜"。

**练习 2**：修改 ChatBot，让它在每次对话时打印 token 使用量。提示：`response.usage` 包含了 token 信息。

**练习 3**：实现一个"总结上一轮对话"的功能。当对话超过 20 轮时，自动把前 10 轮对话总结成一段话，替换原来的历史。

---

## 第 3 章：Prompt 工程实战

### 3.1 什么是 Prompt？

Prompt 就是你**对 AI 说的话**。同样的问题，不同的问法，得到的答案质量天差地别。

**对比实验**：
```
❌ 差的 Prompt：
"介绍一下 Python"

✅ 好的 Prompt：
"你是一个有 10 年经验的 Python 讲师。请用通俗易懂的语言，向一个完全没有编程基础的初学者介绍 Python 是什么、能用来做什么。请包含 3 个具体的应用场景例子。回答控制在 300 字以内。"
```

试试看，效果完全不同。

### 3.2 Prompt 的万能公式

记住这个公式，90% 的场景都能写出好 Prompt：

```
好 Prompt = 角色 + 任务 + 背景 + 输入 + 输出格式 + 约束
```

| 部分 | 说明 | 示例 |
|------|------|------|
| 角色 | 让 AI 扮演什么角色 | "你是一个资深的数据分析师" |
| 任务 | 要做什么 | "请分析以下销售数据" |
| 背景 | 补充上下文 | "这是某电商 2024 年 Q3 的数据" |
| 输入 | 具体处理的内容 | [粘贴数据] |
| 输出格式 | 回答的格式 | "请用表格输出，包含以下列..." |
| 约束 | 限制条件 | "不要编造数据，不确定的填'未知'" |

**实战模板**：
```python
PROMPT = """\
# 角色
你是一个{role}

# 任务
{task}

# 背景
{context}

# 输入
{input_data}

# 输出格式
{output_format}

# 约束
{constraints}
"""

# 使用
prompt = PROMPT.format(
    role="翻译专家，精通中英互译",
    task="将以下中文翻译成英文",
    context="这是一封商务邮件",
    input_data="您好，关于上次讨论的合作方案，我们有一些修改意见...",
    output_format="请输出英文翻译，保持商务邮件的正式语气",
    constraints="不要改变原意，专业术语保持准确"
)
```

### 3.3 让 AI 输出 JSON（结构化输出）

这是 AI 应用开发中最常用的技巧之一：**让 AI 输出机器可读的格式**。

```python
import json

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

prompt = """\
请分析以下新闻，提取关键信息。

新闻：苹果公司今日发布了新一代 iPhone，搭载最新的 A18 芯片，性能比上一代提升 30%。
新手机还改进了摄像头系统，支持 4K 120fps 视频录制。售价从 799 美元起。

请严格按照以下 JSON 格式输出，不要输出任何其他文字：
{
  "title": "新闻标题",
  "company": "涉及的公司",
  "product": "产品名称",
  "key_features": ["特性1", "特性2", "特性3"],
  "price": "价格信息（如果没有就填null）",
  "category": "科技/财经/体育/娱乐/政治/其他"
}
"""

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.1,  # 低温度，让输出更稳定
)

# 提取 JSON
text = response.choices[0].message.content
print("原始输出：", text)

# 清理可能的 Markdown 代码块
text = text.strip()
if text.startswith("```json"):
    text = text[7:]
if text.startswith("```"):
    text = text[3:]
if text.endswith("```"):
    text = text[:-3]
text = text.strip()

# 解析 JSON
data = json.loads(text)
print("解析后：", data)
print("公司：", data["company"])
print("特性：", data["key_features"])
```

**为什么 temperature 设成 0.1？**
- 因为我们需要格式稳定的 JSON 输出
- temperature 越低，输出越确定、越稳定
- 对于结构化输出，建议 0.0-0.3

### 3.4 Chain of Thought（思维链）

**问题**：有些复杂问题，AI 直接回答经常出错。

**解决**：让 AI "先思考，再回答"。

```python
# ❌ 直接问（容易错）
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "一个农场有鸡和兔子共35个头，94只脚。各多少只？"}]
)
print(response.choices[0].message.content)
# 可能答错

# ✅ 让它先思考（准确率高很多）
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": """
一个农场有鸡和兔子共35个头，94只脚。各多少只？

请一步步思考：
1. 先列出已知条件
2. 设立方程
3. 解方程
4. 最后给出答案
"""}]
)
print(response.choices[0].message.content)
```

**原理**：让 AI 把推理过程"写出来"，相当于给它更多的计算空间。每一步的思考结果，都是下一步的输入。

### 3.5 Few-shot（给示例）

当 AI 不理解你要的格式或风格时，给它几个例子。

```python
prompt = """\
请判断以下评论的情感。输出格式：{"sentiment": "positive" | "negative" | "neutral"}

示例：
评论："这家餐厅太好吃了！服务也很棒！"
输出：{"sentiment": "positive"}

评论："等了半小时才上菜，味道也很一般。"
输出：{"sentiment": "negative"}

评论："明天开会改到下午3点。"
输出：{"sentiment": "neutral"}

---
现在请判断：
评论："产品质量还可以，就是价格有点贵，性价比不高。"
输出："""

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": prompt}],
    temperature=0.1,
)
print(response.choices[0].message.content)
```

### 3.6 练习题

**练习 1**：写一个 Prompt，让 AI 充当"代码审查员"，输入一段 Python 代码，输出包含"评分（1-10）、发现的问题列表、改进建议"的 JSON。

**练习 2**：用 Few-shot 方式让 AI 做"单位换算"。给 3 个示例（如"5公里 = 5000米"），然后测试"3.5英里 = ?公里"。

**练习 3**：对比实验。同一个数学题，分别用"直接问"和"让它一步步思考"两种方式提问，比较哪个答案更准确。

---

## 第 4 章：RAG 从零到一

### 4.1 RAG 是什么？为什么需要它？

**问题**：大模型有个致命弱点——它不知道你的私有数据。

比如你公司的产品手册、内部文档、客户数据，大模型训练时没见过，它回答不了。

**错误做法**：把整个文档塞进 prompt。
```
❌ 问题：
1. Context Window 有限（装不下大文档）
2. 信息太多，AI 会"迷失在中间"（lost in the middle）
3. 每次调用都传整个文档，费钱
```

**正确做法**：RAG（Retrieval-Augmented Generation，检索增强生成）

```
RAG 的思路：
1. 先把文档切成小块（chunks）
2. 给每个小块生成一个"指纹"（Embedding）
3. 把指纹存进数据库（向量数据库）
4. 用户提问时，先搜索最相关的小块
5. 只把相关的小块 + 问题一起给 AI
6. AI 基于这些上下文回答
```

**类比**：
- 大模型 = 一个学霸
- 你的文档 = 一本厚厚的参考书
- RAG = 先查目录和索引找到相关章节（检索），再把那几页给学霸看（增强），学霸基于这些信息回答（生成）

### 4.2 第一步：安装必要的库

```bash
pip install langchain langchain-openai langchain-community
pip install chromadb
pip install tiktoken
```

### 4.3 第二步：准备示例文档

```python
# 创建一份示例文档（Python 基础知识）
SAMPLE_DOCUMENT = """\
# Python 基础知识

## 变量和数据类型
Python 是一种动态类型语言，变量不需要声明类型。
常见的数据类型包括：
- int（整数）：x = 10
- float（浮点数）：y = 3.14
- str（字符串）：name = "Python"
- bool（布尔值）：is_true = True
- list（列表）：nums = [1, 2, 3]
- tuple（元组）：coords = (10, 20)
- dict（字典）：person = {"name": "张三", "age": 25}

## 列表（list）
列表是 Python 中最常用的数据结构之一。
特点：
- 有序的
- 可变的（可以添加、删除、修改元素）
- 可以包含不同类型的元素

常用操作：
- 创建：my_list = [1, 2, 3]
- 访问：my_list[0] → 第一个元素
- 添加：my_list.append(4)
- 删除：my_list.remove(2) 或 del my_list[1]
- 长度：len(my_list)
- 切片：my_list[1:3] → [2, 3]

## 元组（tuple）
元组和列表很像，但有一个关键区别：
- 元组是不可变的（创建后不能修改）
- 用圆括号 () 表示

使用场景：
- 存储不应该被修改的数据（如坐标、配置）
- 作为字典的键（列表不能做键，元组可以）
- 函数返回多个值时（return x, y 实际返回的是元组）

## 字典（dict）
字典是键值对的集合。
特点：
- 无序的（Python 3.7+ 保持插入顺序）
- 键必须是唯一的
- 键必须是不可变类型（字符串、数字、元组）

常用操作：
- 创建：my_dict = {"name": "张三", "age": 25}
- 访问：my_dict["name"] → "张三"
- 添加/修改：my_dict["city"] = "北京"
- 删除：del my_dict["age"]
- 获取所有键：my_dict.keys()
- 获取所有值：my_dict.values()

## 函数
函数是一段可重复使用的代码块。

定义函数：
def greet(name):
    return f"你好, {name}!"

调用函数：
result = greet("张三")  # 返回 "你好, 张三!"

默认参数：
def power(base, exponent=2):
    return base ** exponent

power(3)    # 9 (3的平方)
power(3, 3) # 27 (3的立方)
"""

# 保存到文件
with open("python_basics.md", "w") as f:
    f.write(SAMPLE_DOCUMENT)
```

### 4.4 第三步：文档切分（Chunking）

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 读取文档
with open("python_basics.md", "r") as f:
    document = f.read()

# 创建分块器
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,      # 每个 chunk 最多 300 字符
    chunk_overlap=50,    # 相邻 chunk 重叠 50 字符（防止信息被切断）
    separators=["\n\n", "\n", "## ", "。", "；", "，", " ", ""]  # 切分优先级
)

# 切分
chunks = splitter.split_text(document)

print(f"文档被切分为 {len(chunks)} 个 chunk\n")
for i, chunk in enumerate(chunks):
    print(f"=== Chunk {i+1} (长度: {len(chunk)}) ===")
    print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
    print()
```

**为什么要重叠（overlap）？**
```
如果没有重叠：
Chunk 1: "...Python 中列表和元组的"
Chunk 2: "区别在于列表是可变的..."
→ "列表和元组的区别"这个信息被切断了

有重叠：
Chunk 1: "...Python 中列表和元组的区别在于..."
Chunk 2: "列表和元组的区别在于列表是可变的..."
→ 两个 chunk 都包含完整信息
```

### 4.5 第四步：生成 Embedding 并存入向量数据库

```python
import chromadb
from openai import OpenAI
import os

# 初始化客户端
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

# 创建向量数据库
chroma_client = chromadb.Client()  # 内存模式，适合开发
collection = chroma_client.create_collection(name="python_docs")

def get_embedding(text: str) -> list[float]:
    """调用 API 获取文本的 embedding（向量表示）"""
    response = client.embeddings.create(
        model="text-embedding-3-small",  # 或者用其他 embedding 模型
        input=text
    )
    return response.data[0].embedding

# 将每个 chunk 存入向量数据库
for i, chunk in enumerate(chunks):
    embedding = get_embedding(chunk)
    collection.add(
        documents=[chunk],          # 原始文本
        embeddings=[embedding],     # 向量表示
        ids=[f"chunk_{i}"],         # 唯一 ID
        metadatas=[{"source": "python_basics.md", "chunk_id": i}]  # 元数据
    )

print(f"✅ 已将 {len(chunks)} 个 chunk 存入向量数据库")
```

**Embedding 是什么？**
```
Embedding 就是把文字变成一串数字（向量）。
语义相似的文字，对应的数字向量在空间中距离近。

例如：
"列表是可变的"  → [0.12, -0.34, 0.56, ..., 0.78]  (1536 个数字)
"元组是不可变的" → [0.11, -0.33, 0.55, ..., 0.79]  (和上面很接近)
"今天天气很好"   → [0.99, 0.88, -0.12, ..., 0.33]  (和上面差很远)
```

### 4.6 第五步：检索 + 回答

```python
def query_rag(question: str, top_k: int = 2) -> str:
    """
    RAG 问答：
    1. 将问题转为 embedding
    2. 在向量数据库中搜索最相关的 chunk
    3. 将相关 chunk + 问题一起发给 AI
    4. AI 基于上下文回答
    """
    # Step 1: 获取问题的 embedding
    question_embedding = get_embedding(question)
    
    # Step 2: 检索最相关的 chunk
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "distances"]
    )
    
    retrieved_docs = results["documents"][0]
    distances = results["distances"][0]
    
    print(f"📚 检索到 {len(retrieved_docs)} 个相关文档片段:")
    for i, (doc, dist) in enumerate(zip(retrieved_docs, distances)):
        print(f"  [{i+1}] 距离: {dist:.4f} | 内容: {doc[:80]}...")
    print()
    
    # Step 3: 构建 Prompt
    context = "\n\n".join([f"【片段{i+1}】\n{doc}" for i, doc in enumerate(retrieved_docs)])
    
    prompt = f"""\
你是一个 Python 知识助手。请根据以下参考资料回答问题。

# 参考资料
{context}

# 问题
{question}

# 要求
1. 答案必须基于上述参考资料
2. 如果资料中没有相关信息，请说"根据提供的资料，我无法回答这个问题"
3. 不要编造任何信息
4. 回答要简洁准确
"""
    
    # Step 4: 调用 AI
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=500,
    )
    
    return response.choices[0].message.content


# ===== 测试 =====
print("=== 测试 1：文档中的问题 ===")
answer = query_rag("Python 中 list 和 tuple 有什么区别？")
print(f"AI 回答：{answer}\n")

print("=== 测试 2：文档中的问题 ===")
answer = query_rag("字典的键可以是什么类型？")
print(f"AI 回答：{answer}\n")

print("=== 测试 3：文档中没有的问题 ===")
answer = query_rag("Java 和 Python 哪个更适合大数据？")
print(f"AI 回答：{answer}\n")
```

### 4.7 完整可运行的 RAG 系统

把以上步骤整合成一个类：

```python
import chromadb
import json
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

class SimpleRAG:
    """一个简单但完整的 RAG 系统"""
    
    def __init__(self, api_key: str, base_url: str, model: str = "deepseek-chat"):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.chroma_client = chromadb.Client()
        self.collection = None
        self.model = model
    
    def load_document(self, file_path: str, chunk_size: int = 300, chunk_overlap: int = 50):
        """加载并切分文档"""
        with open(file_path, "r") as f:
            text = f.read()
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "## ", "。", "；", "，", " ", ""]
        )
        self.chunks = splitter.split_text(text)
        print(f"📄 文档切分为 {len(self.chunks)} 个 chunk")
    
    def build_index(self, collection_name: str = "my_docs"):
        """构建向量索引"""
        self.collection = self.chroma_client.create_collection(name=collection_name)
        
        for i, chunk in enumerate(self.chunks):
            embedding = self._get_embedding(chunk)
            self.collection.add(
                documents=[chunk],
                embeddings=[embedding],
                ids=[f"chunk_{i}"],
                metadatas=[{"chunk_id": i}]
            )
        print(f"✅ 索引构建完成，共 {len(self.chunks)} 个文档片段")
    
    def query(self, question: str, top_k: int = 2) -> dict:
        """查询并返回答案和引用"""
        # 检索
        question_embedding = self._get_embedding(question)
        results = self.collection.query(
            query_embeddings=[question_embedding],
            n_results=top_k,
            include=["documents", "metadatas"]
        )
        
        context = "\n\n".join([f"【片段{i+1}】\n{doc}" for i, doc in enumerate(results["documents"][0])])
        
        # 构建 prompt
        prompt = f"""请基于以下参考资料回答问题。

参考资料：
{context}

问题：{question}

要求：
1. 答案必须基于参考资料
2. 如果资料中没有答案，回复"根据提供的资料，无法回答此问题"
3. 不要编造信息
4. 回答要简洁"""
        
        # 调用 AI
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        
        return {
            "answer": response.choices[0].message.content,
            "sources": [
                {"chunk_id": m["chunk_id"], "text": doc[:100]}
                for m, doc in zip(results["metadatas"][0], results["documents"][0])
            ]
        }
    
    def _get_embedding(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding


# ===== 完整使用流程 =====
rag = SimpleRAG(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

# 1. 加载文档
rag.load_document("python_basics.md")

# 2. 构建索引
rag.build_index()

# 3. 查询
result = rag.query("Python 中 list 和 tuple 有什么区别？")
print("\n回答：", result["answer"])
print("来源：", result["sources"])
```

### 4.8 练习题

**练习 1**：用你自己的文档（可以是任何 txt 文件）替换示例文档，测试 RAG 系统。

**练习 2**：修改 RAG 系统，让它在回答时引用具体的文档片段（类似论文引用）。

**练习 3**：调整 chunk_size（100/300/500/1000），对比不同设置下检索结果的准确性。哪个最合适？

---

## 第 5 章：让 AI 学会使用工具

### 5.1 什么是 Function Calling？

到目前为止，AI 只能"说话"。Function Calling 让 AI 能"做事"。

**原理**：
```
1. 你告诉 AI："你可以使用这些工具" + 每个工具的名称、参数、用途
2. AI 判断是否需要调用工具
3. 如果需要，AI 输出："我想调用 X 工具，参数是 Y"
4. 你的代码执行这个工具，拿到结果
5. 把结果返回给 AI
6. AI 基于结果生成最终回复
```

**类比**：
- AI = 大脑
- 工具 = 手脚
- Function Calling = 大脑对手脚说："去帮我拿那个东西"

### 5.2 定义工具

```python
# 定义工具：每个工具用 JSON Schema 描述
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "获取指定城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如'北京'、'Shanghai'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "温度单位，默认摄氏度"
                    }
                },
                "required": ["city"]  # city 是必填的
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学计算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '2 + 3 * 4'"
                    }
                },
                "required": ["expression"]
            }
        }
    }
]
```

### 5.3 实现工具执行

```python
import json

def execute_tool(tool_name: str, arguments: dict) -> str:
    """执行工具并返回结果（JSON 字符串）"""
    
    if tool_name == "get_current_weather":
        city = arguments["city"]
        # 实际场景中这里应该调用天气 API
        # 这里我们用模拟数据
        import random
        weather_data = {
            "city": city,
            "temperature": random.randint(15, 35),
            "condition": random.choice(["晴", "多云", "小雨", "阴"]),
            "humidity": random.randint(40, 80),
        }
        return json.dumps(weather_data, ensure_ascii=False)
    
    elif tool_name == "calculate":
        expression = arguments["expression"]
        try:
            # 注意：实际项目中 eval 有安全风险，这里仅做演示
            result = eval(expression)
            return json.dumps({"expression": expression, "result": result})
        except Exception as e:
            return json.dumps({"error": str(e)})
    
    else:
        return json.dumps({"error": f"未知工具: {tool_name}"})
```

### 5.4 完整流程

```python
from openai import OpenAI
import os
import json

client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

def chat_with_tools(user_message: str, tools: list) -> str:
    """带工具调用的对话"""
    
    messages = [{"role": "user", "content": user_message}]
    
    # 第 1 步：发送给 AI（带工具描述）
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        tools=tools,
        tool_choice="auto",  # 让 AI 自己决定要不要调用工具
    )
    
    assistant_message = response.choices[0].message
    
    # 检查 AI 是否要调用工具
    if assistant_message.tool_calls:
        print(f"🔧 AI 决定调用 {len(assistant_message.tool_calls)} 个工具")
        
        # 把 AI 的回复加入消息列表
        messages.append(assistant_message)
        
        # 执行每个工具调用
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            
            print(f"  调用 {tool_name}({arguments})")
            
            # 执行工具
            result = execute_tool(tool_name, arguments)
            print(f"  结果: {result}")
            
            # 把结果加入消息列表
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })
        
        # 第 2 步：把工具结果发给 AI，让它生成最终回复
        final_response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
        )
        
        return final_response.choices[0].message.content
    
    else:
        # AI 不需要调用工具，直接回复
        return assistant_message.content


# ===== 测试 =====
print("=== 测试 1：需要调用工具 ===")
answer = chat_with_tools("今天北京天气怎么样？", TOOLS)
print(f"最终回答: {answer}\n")

print("=== 测试 2：需要调用工具 ===")
answer = chat_with_tools("计算 (125 + 75) * 3 等于多少？", TOOLS)
print(f"最终回答: {answer}\n")

print("=== 测试 3：不需要调用工具 ===")
answer = chat_with_tools("你好，请介绍一下你自己", TOOLS)
print(f"最终回答: {answer}\n")
```

**运行结果示例**：
```
=== 测试 1：需要调用工具 ===
🔧 AI 决定调用 1 个工具
  调用 get_current_weather({'city': '北京', 'unit': 'celsius'})
  结果: {"city": "北京", "temperature": 28, "condition": "晴", "humidity": 55}
最终回答: 今天北京天气晴朗，气温28°C，湿度55%。

=== 测试 2：需要调用工具 ===
🔧 AI 决定调用 1 个工具
  调用 calculate({'expression': '(125 + 75) * 3'})
  结果: {"expression": "(125 + 75) * 3", "result": 600}
最终回答: (125 + 75) × 3 = 600

=== 测试 3：不需要调用工具 ===
最终回答: 你好！我是一个 AI 助手，可以帮你回答问题、提供建议、协助完成任务...
```

### 5.5 多步工具调用

有些问题需要调用多个工具。比如"北京和上海的温差是多少？"需要：
1. 查北京天气
2. 查上海天气
3. 计算温差

```python
# 测试多步调用
answer = chat_with_tools("北京和上海的温差是多少？先查两地天气再计算", TOOLS)
print(answer)
```

**运行结果**：
```
🔧 AI 决定调用 2 个工具（并行）
  调用 get_current_weather({'city': '北京'})
  结果: {"city": "北京", "temperature": 28, ...}
  调用 get_current_weather({'city': '上海'})
  结果: {"city": "上海", "temperature": 32, ...}
  
  （AI 可能会再调用 calculate 来计算差值）

最终回答: 北京气温28°C，上海气温32°C，两地温差为4°C。
```

### 5.6 工具调用的最佳实践

**1. 工具描述要详细**
```json
// ❌ 不好的描述
{"name": "weather", "description": "天气"}

// ✅ 好的描述
{"name": "get_current_weather", "description": "获取指定城市的当前天气信息，包括温度、天气状况、湿度。适合回答关于天气的查询。不适用于天气预报或历史天气查询。"}
```

**2. 参数描述要具体**
```json
"city": {
    "type": "string",
    "description": "城市名称。支持中文（如'北京'）和英文（如'Beijing'）"
}
```

**3. 用 enum 限制选项**
```json
"unit": {
    "type": "string",
    "enum": ["celsius", "fahrenheit"]  // 只能选这两个
}
```

**4. 工具太多时做筛选**
如果有 50 个工具，不要全部传给 AI。先根据用户问题语义匹配选出最相关的 5-10 个。

### 5.7 练习题

**练习 1**：添加一个新工具 `search_wikipedia`，参数是 `query`（搜索关键词），返回模拟的维基百科摘要。然后测试"搜索一下什么是机器学习"。

**练习 2**：修改工具执行函数，添加超时处理。如果工具执行超过 5 秒，返回 `{"error": "工具执行超时"}`。

**练习 3**：实现一个"工具调用历史"功能，记录每次调用的工具名称、参数、结果，方便调试。

---

## 第 6 章：构建你的第一个 Agent

### 6.1 Agent 是什么？

到目前为止，我们的 AI 只能做**单步操作**：
- 问 → 答
- 问 → 调工具 → 答

**Agent 的区别**：它能**循环思考 → 行动 → 观察 → 再思考 → 再行动**，直到完成任务。

**类比**：
- 普通对话 = 问答机器（你问一句它答一句）
- Function Calling = 问答机器 + 工具（它能帮你查天气）
- **Agent = 一个有目标的助手**（你说"帮我规划旅行"，它会自己查天气、查景点、订酒店、算预算，一步步完成）

### 6.2 ReAct 模式（最经典的 Agent 模式）

ReAct = **Re**asoning（推理） + **Act**ing（行动）

```
Thought: 我需要先查北京的天气
Action: get_weather(city="北京")
Observation: {"temperature": 25, "condition": "晴"}

Thought: 北京25度晴天，接下来查上海的天气
Action: get_weather(city="上海")  
Observation: {"temperature": 30, "condition": "多云"}

Thought: 北京25度，上海30度，温差5度，上海更热
Final Answer: 上海比北京热5°C
```

### 6.3 从零实现 ReAct Agent

```python
from openai import OpenAI
import os
import json
import re

class ReActAgent:
    """从零实现 ReAct Agent"""
    
    MAX_STEPS = 10  # 最多循环 10 步，防止无限循环
    
    def __init__(self, tools: list, api_key: str, base_url: str):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.tools = tools
        self.tool_map = {t["function"]["name"]: t for t in tools}
        self.conversation_history = []
    
    def run(self, question: str) -> dict:
        """
        执行 ReAct 循环
        
        返回：{
            "success": bool,
            "answer": str,
            "steps": [...]  # 每步的详细记录
        }
        """
        self.conversation_history = []
        steps = []
        
        # 构建系统 prompt
        system_prompt = self._build_system_prompt()
        messages = [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": question})
        
        for step_num in range(1, self.MAX_STEPS + 1):
            # 第 1 步：让 AI 思考并决定行动
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
            )
            
            assistant_msg = response.choices[0].message
            
            # 检查是否有工具调用
            if assistant_msg.tool_calls:
                # 记录 Thought
                thought = assistant_msg.content or "（AI 决定调用工具）"
                
                # 执行工具
                tool_calls = []
                for tc in assistant_msg.tool_calls:
                    tool_name = tc.function.name
                    args = json.loads(tc.function.arguments)
                    result = self._execute(tool_name, args)
                    tool_calls.append({
                        "tool": tool_name,
                        "args": args,
                        "result": result
                    })
                
                # 把 AI 的回复和工具结果都加入消息历史
                messages.append(assistant_msg)
                for tc, tcall in zip(assistant_msg.tool_calls, tool_calls):
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tcall["result"]
                    })
                
                steps.append({
                    "step": step_num,
                    "thought": thought,
                    "action": f"{tool_calls[0]['tool']}({tool_calls[0]['args']})",
                    "observation": tool_calls[0]["result"]
                })
                
            else:
                # AI 没有调用工具 → 说明它给出了 Final Answer
                final_answer = assistant_msg.content
                steps.append({
                    "step": step_num,
                    "thought": "任务完成，给出最终答案",
                    "final_answer": final_answer
                })
                
                return {
                    "success": True,
                    "answer": final_answer,
                    "steps": steps
                }
        
        # 超过最大步数
        return {
            "success": False,
            "answer": "任务未完成，超过最大执行步数",
            "steps": steps
        }
    
    def _build_system_prompt(self) -> str:
        """构建系统 prompt，告诉 AI 如何使用 ReAct 模式"""
        tool_desc = "\n".join([
            f"- {t['function']['name']}: {t['function']['description']}"
            for t in self.tools
        ])
        
        return f"""\
你是一个智能助手，可以调用工具来完成任务。

你可以使用以下工具：
{tool_desc}

工作流程：
1. 思考（Thought）：分析当前情况，决定下一步做什么
2. 行动（Action）：如果需要，调用一个或多个工具
3. 观察（Observation）：查看工具返回的结果
4. 重复以上步骤，直到能给出最终答案
5. 当你有足够的信息时，直接给出最终回答，不要再调用工具

注意：
- 每次只调用当前需要的工具，不要一次性调用所有工具
- 如果问题不需要工具就能回答，直接给出答案
- 如果信息已经足够，不要再调用工具
"""
    
    def _execute(self, tool_name: str, args: dict) -> str:
        """执行工具"""
        if tool_name == "get_current_weather":
            import random
            data = {
                "city": args["city"],
                "temperature": random.randint(15, 35),
                "condition": random.choice(["晴", "多云", "小雨"]),
            }
            return json.dumps(data, ensure_ascii=False)
        elif tool_name == "calculate":
            try:
                result = eval(args["expression"])
                return json.dumps({"result": result})
            except Exception as e:
                return json.dumps({"error": str(e)})
        return json.dumps({"error": f"未知工具: {tool_name}"})


# ===== 测试 =====
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "获取指定城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "执行数学计算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式"}
                },
                "required": ["expression"]
            }
        }
    }
]

agent = ReActAgent(
    tools=TOOLS,
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

print("=== 测试：简单查询 ===")
result = agent.run("今天北京天气怎么样？")
print(f"答案: {result['answer']}")
print(f"步骤数: {len(result['steps'])}")
for step in result["steps"]:
    print(f"  Step {step['step']}: {step.get('action', step.get('final_answer', ''))}")

print("\n=== 测试：多步推理 ===")
result = agent.run("北京和上海哪个城市更热？温差多少？")
print(f"答案: {result['answer']}")
print(f"步骤数: {len(result['steps'])}")
for step in result["steps"]:
    print(f"  Step {step['step']}: Thought: {step['thought']}")
    if "action" in step:
        print(f"           Action: {step['action']}")
        print(f"           Result: {step['observation']}")
```

### 6.4 理解 Agent 的核心循环

```
                    ┌──────────────┐
                    │  接收目标     │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Thought     │ ← AI 分析当前状态，决定做什么
                    │  （思考）     │
                    └──────┬───────┘
                           │
              ┌────────────┼────────────┐
              │            │            │
       需要调用工具    有足够信息     超过步数限制
              │            │            │
       ┌──────▼──────┐ ┌───▼────┐  ┌──▼────┐
       │   Action    │ │ 回答   │  │ 失败  │
       │  （调用工具）│ │        │  │       │
       └──────┬──────┘ └────────┘  └───────┘
              │
       ┌──────▼──────┐
       │ Observation │ ← 拿到工具结果
       │  （观察）    │
       └──────┬──────┘
              │
              ▼
        （回到 Thought，继续循环）
```

### 6.5 Agent vs 普通对话的区别

| 维度 | 普通对话 | Function Calling | Agent |
|------|---------|-----------------|-------|
| 能力 | 只能说话 | 说话 + 调工具 | 说话 + 调工具 + 循环推理 |
| 主动性 | 被动回答问题 | 被动决定是否调工具 | 主动规划步骤 |
| 循环 | 无 | 最多 1 轮工具调用 | 多轮循环直到完成 |
| 适用场景 | 聊天、问答 | 单次查询 | 多步任务、复杂规划 |
| 示例 | "你好" | "北京天气？" | "帮我规划旅行" |

### 6.6 练习题

**练习 1**：添加一个 `search_web` 工具，让 Agent 能完成"搜索信息"的任务。

**练习 2**：给 Agent 添加记忆功能，让它在多轮对话时能记住之前的上下文。

**练习 3**：实现一个"任务规划 Agent"：用户说"我要去北京旅行3天"，Agent 自动规划查天气、查景点、查酒店、算预算的步骤。

---

## 第 7 章：常见错误排查手册

### 7.1 环境相关错误

| 错误信息 | 原因 | 解决方法 |
|---------|------|---------|
| `ModuleNotFoundError: No module named 'xxx'` | 没安装包 | `pip install xxx` |
| `ModuleNotFoundError` 但已安装 | 没激活虚拟环境 | `source venv/bin/activate` |
| `pip: command not found` | pip 没装 | `python3 -m ensurepip` |
| Python 版本太低 | 需要 3.10+ | 下载新版 Python |

### 7.2 API 相关错误

| 错误信息 | 原因 | 解决方法 |
|---------|------|---------|
| `AuthenticationError / 401` | API Key 错误 | 检查 Key 是否正确复制 |
| `RateLimitError / 429` | 请求太频繁 | 等待后重试，或用指数退避 |
| `BadRequestError / 400` | 参数不对 | 检查 model 名称、messages 格式 |
| `TimeoutError` | 请求超时 | 增加 timeout 参数，或检查网络 |
| `ConnectionError` | 网络不通 | 检查代理设置，或换服务商 |

### 7.3 代码相关错误

| 错误 | 原因 | 解决方法 |
|------|------|---------|
| `KeyError: 'content'` | 访问了不存在的字典键 | 先用 `.get("key")` 或检查返回结构 |
| JSON 解析失败 | AI 输出的不是合法 JSON | 用第 3 章的后处理方法提取 |
| 工具调用不执行 | AI 没识别到工具 | 检查工具描述是否清晰 |
| Agent 无限循环 | 没有设置 MAX_STEPS | 一定要设置最大步数限制 |
| RAG 回答不准确 | 没检索到相关内容 | 检查 chunking 策略和 embedding 模型 |

### 7.4 RAG 专项排查

```python
# 调试 RAG 时，打印中间结果来定位问题
def debug_rag(question: str):
    """调试 RAG 的每个环节"""
    # 1. 检查问题 embedding 是否正常
    q_emb = get_embedding(question)
    print(f"问题 embedding 维度: {len(q_emb)}")
    
    # 2. 检查检索结果
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    print(f"检索到 {len(results['documents'][0])} 个结果")
    for i, doc in enumerate(results["documents"][0]):
        print(f"  [{i}] {doc[:100]}...")
    
    # 3. 检查 prompt 构建
    context = "\n\n".join(results["documents"][0])
    print(f"上下文总长度: {len(context)} 字符")
    
    # 4. 检查 AI 回复
    # ...
```

### 7.5 Agent 专项排查

| 问题 | 排查方法 |
|------|---------|
| Agent 不调用工具 | 检查工具描述是否清晰，system prompt 是否鼓励使用工具 |
| Agent 无限循环 | 设置 MAX_STEPS，检查工具返回是否包含足够信息 |
| Agent 重复调用同一工具 | 检查是否有"已经调用过"的记忆机制 |
| Agent 回答工具结果错误 | 打印工具返回，检查格式是否正确 |
| Agent 忽略约束 | 在 system prompt 中更强调约束，降低 temperature |

---

## 附录 A：术语表

| 术语 | 英文 | 解释 |
|------|------|------|
| LLM | Large Language Model | 大语言模型，如 GPT、Claude |
| Token | Token | 模型处理文本的基本单位 |
| Prompt | Prompt | 给 AI 的输入文本 |
| Temperature | Temperature | 控制输出随机性的参数 |
| Context Window | Context Window | 模型一次能处理的最大文本长度 |
| Embedding | Embedding | 将文本转换为向量的过程 |
| Vector DB | Vector Database | 存储和检索向量的数据库 |
| RAG | Retrieval-Augmented Generation | 检索增强生成 |
| Chunking | Chunking | 将长文档切分为小块 |
| Function Calling | Function Calling | 让模型输出结构化的工具调用请求 |
| Agent | Agent | 能自主规划、行动的智能体 |
| ReAct | Reasoning + Acting | 推理和行动交替的 Agent 模式 |
| CoT | Chain of Thought | 思维链，让模型逐步推理 |
| Few-shot | Few-shot | 给模型几个示例来提高输出质量 |
| Hallucination | Hallucination | 幻觉，模型编造不存在的信息 |
| Multi-Agent | Multi-Agent | 多个 Agent 协作完成任务 |
| MCP | Model Context Protocol | 标准化的工具连接协议 |
| LLMOps | LLMOps | LLM 应用的运维和监控 |
| Golden Dataset | Golden Dataset | 用于评估的高质量测试集 |

---

## 附录 B：练习题参考答案

### 第 2 章练习答案

**练习 2：打印 token 使用量**
```python
def chat_with_usage(self, user_input: str) -> dict:
    self.messages.append({"role": "user", "content": user_input})
    response = self.client.chat.completions.create(
        model="deepseek-chat",
        messages=self.messages,
        temperature=0.7,
    )
    self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
    
    return {
        "reply": response.choices[0].message.content,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens
    }
```

### 第 3 章练习答案

**练习 1：代码审查 Prompt**
```python
PROMPT = """\
你是一个资深代码审查员。请审查以下 Python 代码。

代码：
```python
{code}
```

请严格按以下 JSON 格式输出：
{
  "score": 1-10的整数,
  "issues": [
    {"severity": "high" | "medium" | "low", "description": "问题描述"}
  ],
  "suggestions": ["改进建议1", "改进建议2"]
}
"""
```

### 第 4 章练习答案

**练习 3：不同 chunk_size 对比**
```python
for size in [100, 300, 500, 1000]:
    chunks = splitter_with_size.split_text(document)
    print(f"chunk_size={size}: {len(chunks)} 个 chunk")
    # 测试每个设置的检索质量
    # ...
```

一般结论：
- chunk_size=100：检索精确但上下文不完整
- chunk_size=300-500：大多数场景的最佳选择
- chunk_size=1000：上下文完整但检索精度下降

---

## 附录 C：推荐学习资源

### 官方文档
- [OpenAI API 文档](https://platform.openai.com/docs)
- [LangChain 文档](https://python.langchain.com/)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)

### 开源项目
- [LangChain](https://github.com/langchain-ai/langchain) — AI 应用框架
- [LlamaIndex](https://github.com/run-llama/llama_index) — RAG 框架
- [AutoGen](https://github.com/microsoft/autogen) — Multi-Agent 框架
- [Chroma](https://github.com/chroma-core/chroma) — 向量数据库
- [Ollama](https://github.com/ollama/ollama) — 本地模型部署

### 学习路径建议
```
第 1-2 周：完成第 1-3 章（基础对话 + Prompt）
第 3-4 周：完成第 4 章（RAG）+ 做一个知识库项目
第 5-6 周：完成第 5 章（Function Calling）
第 7-8 周：完成第 6 章（Agent）+ 做一个完整项目
第 9+ 周：学习第 7-8 阶段知识（评估 + 生产工程化）
```
