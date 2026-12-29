# Chroma RAG Agent 助手

基于 **Chroma 向量数据库 + BGE 中文 Embedding + DeepSeek API** 构建的本地知识库问答（RAG）与 Agent 进阶实战项目。

## ✨ 当前已实现功能
- **基础语义检索**：掌握 Chroma 内存/持久化存储（`PersistentClient`）、元数据标签过滤（`where`）与余弦距离（`cosine`）度量。
- **本地中文向量化**：接入开源中文模型 `BAAI/bge-small-zh-v1.5`，实现离线高精度中文语义检索。
- **完整 RAG 问答闭环**：支持文本滑动窗口切分（Chunking + Overlap）、向量检索（Retrieve）、Prompt 增强（Augment）与 DeepSeek 低温度防幻觉生成（Generate）。
- **多文档 PDF 解析与页码溯源（v2.0）**：基于 `PyMuPDF` 批量读取 `docs/` 下多份 PDF，自研 `clean_pdf_text` 清洗 PDF 排版假换行，结合中文标点优先级的 `RecursiveCharacterTextSplitter` 智能切分，并通过 Chroma `metadatas` 实现回答精准标注来源文件与页码。
- **原生 Tool Calling 双工具 Agent（v3.0）**：不依赖重型框架，基于 `openai` SDK 手写多步推理循环（`max_steps` 防死循环），结合 **Chroma PDF 检索 + SQLite 只读 Text-to-SQL** 双工具智能路由与跨源协同，并通过 **Pydantic v2** 自动生成 Tool Schema、校验参数及实现三层纵深只读安全防御。

## 📁 项目结构
- `agent.py`：**v3.0** 原生 Tool Calling 双工具智能 Agent（Chroma PDF + SQLite + Pydantic，当前稳定版入口）
- `rag_assistant.py`：**v2.0** 多文档 PDF 本地中文 RAG 问答助手（Chroma + DeepSeek）
- `docs/`：企业示例 PDF 知识库目录（`员工手册_2026.pdf`、`IT运维指南.pdf`）
- `reports/`：各版本功能验收报告与运行截图归档
- `requirements.txt`：项目依赖清单

> 💡 **历史版本与配套实验仓**：
> - 历史大版本快照可通过右侧 **Tags**（`v1.0` / `v2.0` / `v3.0`）一键切换查看。
> - 底层原理拆解与分步实验代码（Chroma 检索、原生 Tool Calling、现代 LangChain 6 课、LangGraph 状态图等）已统一分类归档至配套实验仓 👉 [ai-agent-learning-labs](https://github.com/iceyaaaz/ai-agent-learning-labs)。

## 🚀 快速运行

```powershell
# 1. 创建并激活虚拟环境
python -m venv venv
.\venv\Scripts\activate

# 2. 安装依赖（已锁定 tokenizers<1.0 兼容 chromadb 1.5.9）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 配置 DeepSeek API Key 并启动助手
$env:DEEPSEEK_API_KEY="你的DeepSeek_API_Key"

# 启动 v3.0 双工具智能 Agent（推荐）
python agent.py

# 或启动 v2.0 纯 PDF 知识库 RAG 助手（对比体验）
python rag_assistant.py
```
## 🧪 版本验收记录
| 版本 | 核心升级内容 | 详细报告 |
| :--- | :--- | :--- |
| **v2.0** | 多 PDF 解析、假换行清洗、中文智能切分与页码溯源 | [查看 v2.0 验收报告](./reports/v2.0_pdf_rag.md) |
| **v3.0** | 原生 Tool Calling 多步循环、Chroma + SQLite 双工具路由、Pydantic 参数校验与只读防注入 | [查看 v3.0 验收报告](./reports/v3.0_tool_calling.md) |

## 🗺️ 迭代路线图（Roadmap）
- [x] **v1.0**：Chroma 本地中文向量检索 + DeepSeek 基础 RAG 问答闭环
- [x] **v2.0**：支持 `PyMuPDF` 解析真实 PDF 与 `RecursiveCharacterTextSplitter` 按段落智能切分及页码溯源
- [x] **v3.0**：基于原生 `openai` SDK 手写 Tool Calling 多步循环，融合 Chroma PDF 与 SQLite 只读查库双工具，并使用 Pydantic v2 重构 Schema 与校验层
- [ ] **v4.0**：引入 `LangGraph` 状态编排与 `MCP` 标准外部工具接入，完善复杂多步推理与检索优化
- [ ] **v5.0**：基于 `FastAPI`（SSE 流式输出）+ 极简前端 + `Docker Compose` + `Nginx` 反向代理部署上线至云服务器

> 🤝 本项目由 Icey 与 Antigravity (Gemini) 结对学习构建。