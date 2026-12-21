import os
# 1. 设置国内镜像站下载开源模型（必须写在最前面，防止国内直连国外模型库超时）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import chromadb
from chromadb.utils import embedding_functions

# 2. 准备“中文翻译官”：使用开源中文向量模型 BAAI/bge-small-zh-v1.5
# 首次运行会自动下载约 95MB 的模型文件到本地缓存，以后再跑都是秒开
zh_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5"
)

# 3. 连上你刚才建好的同一个硬盘数据库
client = chromadb.PersistentClient(path="./chromadb_db")

# 4. 新建一张专门存中文的表 chinese_kb，把中文翻译官插上去，并指定用余弦距离 cosine
collection = client.get_or_create_collection(
    name="chinese_kb",
    embedding_function=zh_ef,
    metadata={"hnsw:space": "cosine"}
)

# 5. 写入 4 条纯中文公司制度
collection.upsert(
    ids=["zh1", "zh2", "zh3", "zh4"],
    documents=[
        "员工请假需提前一天在钉钉OA系统提交审批，三天以上需总监签字。",
        "差旅报销发票必须在次月5日前贴好单据交给财务部，过期作废。",
        "公司无线网络WiFi名称为Office_5G，初始密码请咨询IT运维部门。",
        "新员工入职满一年即可享受5天带薪年假，年假当年有效。"
    ],
    metadatas=[
        {"category": "考勤"},
        {"category": "财务"},
        {"category": "IT"},
        {"category": "考勤"}
    ]
)

# 6. 灵魂测试：用一句和原文“几乎一字不重”的大白话来提问！
query = "出差花钱了怎么找公司把钱要回来？"
results = collection.query(
    query_texts=[query],
    n_results=2
)

print(f"提问：{query}\n")
for doc, meta, dist in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):
    print(f"余弦距离: {dist:.4f} | 分类: {meta['category']} | 内容: {doc}")