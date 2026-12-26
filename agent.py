import os
# 必须在 import chromadb 之前设置国内镜像，防止下载 BGE 模型超时
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import sqlite3
import pymupdf
import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, field_validator


# ==================== 模块 1：全局配置 ====================
DB_PATH = "company.db"
DOCS_DIR = "docs"
CHROMA_PATH = "./chromadb_db"
COLLECTION_NAME = "company_pdf_kb"


# ==================== 模块 2：数据层初始化（SQLite + Chroma） ====================
def init_db():
    """初始化本地 SQLite 员工演示库（幂等写入，重复运行不产生脏数据）"""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                years_of_service INTEGER NOT NULL,
                used_leave_days INTEGER NOT NULL
            )
        """)
        employees_data = [
            (1, "张三", "研发部", 3, 2),
            (2, "李四", "研发部", 1, 0),
            (3, "王五", "市场部", 6, 3),
            (4, "赵六", "人事部", 11, 5),
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO employees VALUES (?, ?, ?, ?, ?)",
            employees_data,
        )


def clean_pdf_text(text: str) -> str:
    """清洗 PDF 抽取的文本：替换特殊空格，合并 A4 纸排版假换行"""
    text = text.replace("\xa0", " ").strip()
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    merged = []
    for line in lines:
        if merged and len(merged[-1]) >= 30 and not merged[-1].endswith(("。", "！", "？")):
            merged[-1] += line
        else:
            merged.append(line)
    return "\n".join(merged)


def ensure_pdf_kb(docs_dir: str, collection) -> None:
    """若硬盘知识库已有数据则直接复用；若为空（如新克隆仓库）则自动解析 docs/ 下的 PDF 入库"""
    if collection.count() > 0:
        return
    if not os.path.isdir(docs_dir):
        print(f"⚠️ 未找到目录 {docs_dir}，跳过 PDF 导入。")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=30,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    all_ids, all_docs, all_metas = [], [], []
    for filename in os.listdir(docs_dir):
        if not filename.endswith(".pdf"):
            continue
        file_path = os.path.join(docs_dir, filename)
        with pymupdf.open(file_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                clean_text = clean_pdf_text(page.get_text("text"))
                for idx, chunk in enumerate(splitter.split_text(clean_text)):
                    all_ids.append(f"{filename}_p{page_num}_c{idx}")
                    all_docs.append(chunk)
                    all_metas.append({"source": filename, "page": page_num})

    if all_docs:
        collection.upsert(ids=all_ids, documents=all_docs, metadatas=all_metas)


# ==================== 模块 3：Pydantic 参数契约与自动 Schema 生成 ====================
class SearchKBArgs(BaseModel):
    query: str = Field(..., min_length=1, description="简洁明确的检索关键词或问题")
    n_results: int = Field(default=3, ge=1, le=5, description="返回最相关的文档片段数，范围 1~5")


class SqlQueryArgs(BaseModel):
    sql: str = Field(..., min_length=6, description="一条合法的 SQLite SELECT 只读查询语句")

    @field_validator("sql")
    @classmethod
    def validate_select_only(cls, v: str) -> str:
        """护栏 1（校验层）：仅允许单条 SELECT 查询，拦截写操作与多语句注入"""
        clean = v.strip().rstrip(";")
        if not clean.upper().startswith("SELECT"):
            raise ValueError("安全拦截：只允许执行 SELECT 只读查询，禁止修改或删除数据！")
        if ";" in clean:
            raise ValueError("安全拦截：禁止一次执行多条 SQL 语句！")
        return clean


def build_tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    """将 Pydantic 模型自动转换为 OpenAI/DeepSeek 要求的 tools 字典结构"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": args_model.model_json_schema(),
        },
    }


# ==================== 模块 4：初始化客户端 + 真实双工具实现 ====================
api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("请先在终端设置环境变量 DEEPSEEK_API_KEY 后再运行！")
print("⏳ 正在初始化本地数据库与 BGE 中文向量知识库...")
init_db()
zh_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5"
)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=zh_ef,
    metadata={"hnsw:space": "cosine"},
)
ensure_pdf_kb(DOCS_DIR, collection)
print(f"✅ 初始化完成 | SQLite: {DB_PATH} | Chroma 片段数: {collection.count()}")

llm_client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
)


def search_knowledge_base(query: str, n_results: int = 3) -> str:
    """工具 1：在 Chroma PDF 向量库中检索规章制度并返回带文件名与页码的参考片段"""
    total = collection.count()
    if total == 0:
        return "知识库当前为空，未找到相关规定。"
    actual_k = min(n_results, total)
    print(f"  📚 [工具: Chroma PDF] 检索「{query}」（Top {actual_k}）")
    results = collection.query(query_texts=[query], n_results=actual_k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    parts = []
    for doc, meta, dist in zip(docs, metas, dists):
        source_tag = f"{meta['source']} 第{meta['page']}页"
        print(f"     ├─ 距离: {dist:.4f} | 来源: {source_tag}")
        parts.append(f"【来源：{source_tag}】\n{doc}")
    return "\n---\n".join(parts)


def query_database(sql: str) -> str:
    """工具 2：以 SQLite 引擎级只读模式（mode=ro）执行 SELECT 查询"""
    print(f"  🗄️ [工具: SQLite] 执行：{sql}")
    try:
        # 护栏 2（引擎层）：mode=ro 强制只读连接，兜底防御任何写操作
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            cursor = conn.execute(sql)
            columns = [col[0] for col in cursor.description]
            # 最多取 51 条：超出 50 条则截断并提示模型补充 WHERE/LIMIT，防止大表撑爆 Token
            rows = cursor.fetchmany(51)
        if not rows:
            return "查询成功，但没有找到符合条件的记录。"
        truncated = len(rows) > 50
        data = [dict(zip(columns, row)) for row in rows[:50]]
        output = json.dumps(data, ensure_ascii=False)
        if truncated:
            output += "\n（注：匹配记录超过 50 条，已截断展示前 50 条，请补充 WHERE 或 LIMIT 条件）"
        return output
    except Exception as e:
        # 将报错作为普通文本返回给模型，支持下一轮循环自动修正 SQL（Self-Correction）
        return f"SQL 执行报错：{e}"


TOOL_REGISTRY = {
    "search_knowledge_base": {
        "func": search_knowledge_base,
        "args_model": SearchKBArgs,
    },
    "query_database": {
        "func": query_database,
        "args_model": SqlQueryArgs,
    },
}

TOOLS = [
    build_tool_schema(
        name="search_knowledge_base",
        description=(
            "在公司内部 PDF 知识库（员工手册、IT运维指南等）中检索规章制度、"
            "差旅住宿与餐补标准、请假年假制度、VPN配置、账号解锁等文字规定。"
        ),
        args_model=SearchKBArgs,
    ),
    build_tool_schema(
        name="query_database",
        description=(
            "在公司员工 SQLite 数据库中执行只读 SELECT 查询，用于查询员工个人信息、"
            "所属部门、入职年限（工龄）、今年已请年假天数或按部门统计聚合。"
            "表结构：employees(id 员工编号, name 姓名, department 部门, "
            "years_of_service 工龄, used_leave_days 今年已请年假天数)。"
        ),
        args_model=SqlQueryArgs,
    ),
]


def dispatch_tool(func_name: str, raw_arguments: str) -> str:
    """统一调度入口：查找工具 → JSON 解析 → Pydantic 校验 → 执行函数"""
    tool_entry = TOOL_REGISTRY.get(func_name)
    if not tool_entry:
        return f"错误：未注册的工具 {func_name}"
    try:
        raw_dict = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        return f"参数 JSON 格式错误：{e}"
    try:
        validated = tool_entry["args_model"](**raw_dict)
    except ValidationError as e:
        err_msgs = "; ".join(err["msg"] for err in e.errors())
        return f"参数校验失败：{err_msgs}"
    return tool_entry["func"](**validated.model_dump())


# ==================== 模块 5：原生 Tool Calling 多步循环 ====================
def run_agent(question: str, max_steps: int = 6) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "你是严谨专业的企业智能助手，拥有【知识库检索】和【员工数据库查询】两个工具。"
                "1. 普通寒暄直接礼貌回答，无需调用工具；"
                "2. 涉及公司制度规定必须调用知识库工具，并在回答结尾用括号标明来源文件名与页码；"
                "3. 涉及员工数据必须调用数据库工具，严禁编造数据。"
            ),
        },
        {"role": "user", "content": question},
    ]

    step = 0
    while step < max_steps:
        step += 1
        print(f"\n🔄 [第 {step} 轮思考]")
        response = llm_client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            tools=TOOLS,
            temperature=0.1,
        )
        assistant_msg = response.choices[0].message

        if not assistant_msg.tool_calls:
            print(f"🏁 [完成] 共思考 {step} 轮 | 末轮输入 Token: {response.usage.prompt_tokens}")
            return assistant_msg.content

        messages.append(assistant_msg)
        for call in assistant_msg.tool_calls:
            tool_result = dispatch_tool(call.function.name, call.function.arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": tool_result,
            })

    return "⚠️ 已达到最大思考轮数上限，任务已安全终止。"


# ==================== 模块 6：交互式命令行入口 ====================
if __name__ == "__main__":
    print("\n🤖 企业双工具智能 Agent (v3.0：Chroma PDF + SQLite + Pydantic) 已启动！")
    while True:
        user_q = input("\n请输入你的问题（输入 exit 退出）：").strip()
        if not user_q:
            continue
        if user_q.lower() == "exit":
            print("已退出企业智能 Agent。")
            break
        answer = run_agent(user_q)
        print(f"\n💡 [Agent 回答]：\n{answer}")