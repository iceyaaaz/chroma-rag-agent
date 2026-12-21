import os
# 必须在 import 之前设置国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI


# ========== 模块 1：文本切分函数（Chunking） ==========
def split_text(text, chunk_size=100, overlap=20):
    """把长文档按固定字数切成小段，段与段之间保留 overlap 个字的重叠"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        # 关键：下一段起点往回退 overlap 个字，防止把关键句子从中间劈断
        start += chunk_size - overlap
    return chunks


# ========== 模块 2：读取文档 → 切分 → 存入 Chroma ==========
with open("handbook.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

chunks = split_text(raw_text, chunk_size=100, overlap=20)
print(f"文档加载完成，共切分为 {len(chunks)} 个知识片段！")

zh_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5"
)
chroma_client = chromadb.PersistentClient(path="./chromadb_db")
collection = chroma_client.get_or_create_collection(
    name="handbook_rag",
    embedding_function=zh_ef,
    metadata={"hnsw:space": "cosine"}
)

# 列表推导式：自动生成 ["chunk_0", "chunk_1", ...] 作为一一对应的 ids
ids = [f"chunk_{i}" for i in range(len(chunks))]
collection.upsert(ids=ids, documents=chunks)


# ========== 模块 3：连接 DeepSeek 大模型 ==========
llm_client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],  # 从环境变量读取密钥，更安全
    base_url="https://api.deepseek.com"      # 指定 DeepSeek 的服务器地址
)


# ========== 模块 4：RAG 核心问答函数 ==========
def ask_rag(question):
    # 1. [R - 检索] 去 Chroma 查最相关的 2 个片段
    results = collection.query(query_texts=[question], n_results=2)
    retrieved_docs = results["documents"][0]
    distances = results["distances"][0]

    print("\n🔍 [Chroma 帮你翻到的书页]")
    for i, (doc, dist) in enumerate(zip(retrieved_docs, distances)):
        print(f"  片段{i+1} (距离 {dist:.4f}): {doc.strip()}")

    # 2. [A - 增强] 把 2 个片段用分隔线拼成一段“参考资料”，塞进 Prompt
    context = "\n---\n".join(retrieved_docs)
    prompt = f"""请严格且仅根据以下【参考资料】回答用户的【问题】。
如果参考资料中没有提到相关内容，请直接回复“抱歉，知识库里暂未找到相关规定”，绝对不要自己编造！

【参考资料】
{context}

【问题】
{question}
"""

    # 3. [G - 生成] 发给 DeepSeek，让它看资料组织人话回答
    response = llm_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个严谨、友好的公司行政知识库助手。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1  # 温度调低（范围 0~2），数值越低回答越严谨、越忠于原文
    )
    return response.choices[0].message.content


# ========== 模块 5：交互式聊天循环 ==========
print("🤖 知识库问答助手已启动！")
while True:
    user_q = input("\n请输入问题（输入 q 退出）：")
    if user_q.strip().lower() == "q":
        break
    answer = ask_rag(user_q)
    print(f"\n💡 [DeepSeek 回答]：\n{answer}")  