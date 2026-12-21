import chromadb

# 1. 创建客户端（内存模式：数据暂存在电脑内存里，程序结束就清空，适合做实验）
client = chromadb.Client()

# 2. 创建一个集合（相当于在数据库里建一张表，表名叫 my_first_collection）
collection = client.create_collection(name="my_first_collection")

# 3. 往集合里存入 3 条数据
# ids 和 documents 必须是一一对应的列表
collection.add(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "Apple is a sweet red fruit.",
        "Dogs are loyal pets that love to play.",
        "Python is a popular programming language."
    ]
)

# 4. 发起语义搜索：注意 "puppy"（小狗）在上面 3 句话里一个字都没出现过！
results = collection.query(
    query_texts=["puppy"],
    n_results=2  # 只返回意思最接近的前 2 条
)

# 5. 打印结果，看看 Chroma 找得准不准
print(results)