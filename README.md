# Chroma RAG Agent 助手

基于 **Chroma 向量数据库 + BGE 中文 Embedding + DeepSeek API** 构建的本地知识库问答（RAG）与 Agent 进阶实战项目。

## ✨ 当前已实现功能
- **基础语义检索**：掌握 Chroma 内存/持久化存储（`PersistentClient`）、元数据标签过滤（`where`）与余弦距离（`cosine`）度量。
- **本地中文向量化**：接入开源中文模型 `BAAI/bge-small-zh-v1.5`，实现离线高精度中文语义检索。
- **完整 RAG 问答闭环**：支持文本滑动窗口切分（Chunking + Overlap）、向量检索（Retrieve）、Prompt 增强（Augment）与 DeepSeek 低温度防幻觉生成（Generate）。
- **多文档 PDF 解析与页码溯源（v2.0）**：基于 `PyMuPDF` 批量读取 `docs/` 下多份 PDF，自研 `clean_pdf_text` 清洗 PDF 排版假换行，结合中文标点优先级的 `RecursiveCharacterTextSplitter` 智能切分，并通过 Chroma `metadatas` 实现回答精准标注来源文件与页码。

## 📁 项目结构
- `demo1.py`：Chroma 内存模式与语义检索初体验
- `demo2.py`：持久化存储、集合管理与 `where` 元数据过滤
- `demo3_zh.py`：自定义中文 Embedding 模型与余弦距离检索
- `handbook.txt`：模拟企业员工手册知识库文档
- `rag_assistant.py`：完整本地中文 RAG 问答助手（Chroma + DeepSeek）

- `docs/`：企业示例 PDF 知识库目录（`员工手册_2026.pdf`、`IT运维指南.pdf`）
- `reports/`：各版本功能验收报告与运行截图归档
- `demo4_pdf.py`：`PyMuPDF` 逐页抽取真实 PDF 文本实验
- `demo5_split.py`：PDF 假换行清洗与 `RecursiveCharacterTextSplitter` 智能切分实验

## 🚀 快速运行

```powershell
# 1. 创建并激活虚拟环境
python -m venv venv
.\venv\Scripts\activate

# 2. 安装依赖（已锁定 tokenizers<1.0 兼容 chromadb 1.5.9）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 配置 DeepSeek API Key 并启动助手
$env:DEEPSEEK_API_KEY="你的DeepSeek_API_Key"
python rag_assistant.py
```
## 🧪 版本验收记录
| 版本 | 核心升级内容 | 详细报告 |
| :--- | :--- | :--- |
| **v2.0** | 多 PDF 解析、假换行清洗、中文智能切分与页码溯源 | [查看 v2.0 验收报告](./reports/v2.0_pdf_rag.md) |

## 🗺️ 迭代路线图（Roadmap）
- [x] **v1.0**：Chroma 本地中文向量检索 + DeepSeek 基础 RAG 问答闭环
- [x] **v2.0**：支持 `PyMuPDF` 解析真实 PDF 与 `RecursiveCharacterTextSplitter` 按段落智能切分
- [ ] **v3.0**：基于原生 `openai` SDK 手写 Tool Calling，将知识库检索封装为 Agent 工具实现自主决策
- [ ] **v4.0**：结合 MySQL 业务库、FastAPI 流式接口与 LangGraph 状态编排

> 🤝 本项目由 Icey 与 Antigravity (Gemini) 结对学习构建。