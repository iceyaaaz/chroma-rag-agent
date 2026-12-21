import chromadb

# 1. 持久化客户端：数据保存到当前文件夹下的 chroma_db 目录
client = chromadb.PersistentClient(path="./chroma_db")

# 2. 有就打开，没有就新建集合
collection = client.get_or_create_collection(name="company_docs")

# 3. 用 upsert 写入数据，并用 metadatas 给每条文档贴上“部门”和“年份”标签
collection.upsert(
    ids=["doc1", "doc2", "doc3", "doc4"],
    documents=[
        "Employees must submit leave requests 1 day in advance.",
        "Annual leave can be carried over to next year.",
        "Reset your WiFi password by contacting the IT helpdesk.",
        "Laptops are replaced every 3 years for all engineers."
    ],
    metadatas=[
        {"department": "HR", "year": 2025},
        {"department": "HR", "year": 2026},
        {"department": "IT", "year": 2026},
        {"department": "IT", "year": 2025},
    ]
)

# 4. 语义搜索 + 元数据过滤：搜 "vacation days"（假期天数），但限定只查 HR 部门的文档
results = collection.query(
    query_texts=["vacation days"],
    n_results=2,
    where={"department": "HR"}  # 就像 MySQL 里的 WHERE department = 'HR'
)

# 5. 提取第 1 个问题（索引 [0]）对应的三个列表
docs = results["documents"][0]
metas = results["metadatas"][0]
dists = results["distances"][0]

# 6. 用 Python 的 zip() 把三个列表像拉链一样对齐，逐条打印
for doc, meta, dist in zip(docs, metas, dists):
    print(f"距离: {dist:.4f} | 标签: {meta} | 内容: {doc}")