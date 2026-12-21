import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import chromadb
from chromadb.utils import embedding_functions

zh_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name='BAAI/bge-small-zh-v1.5'
)

client = chromadb.PersistentClient(path='./chromadb_db')

collection = client.get_or_create_collection(
    name='chinese_kb',
    embedding_function=zh_ef,
    metadata={'hnsw:space':'cosine'}
)

collection.upsert(
    ids=['zh1','zh2','zh3','zh4'],
    documents=[
        '员工请假需提前一天在钉钉OA系统西郊审批，三天以上需要总监签字。',
        '差旅报销发票必须次月5日前贴好单据交给财务部，过期作废。',
        '公司无线网络WIFI名称为office-5G，初始密码请咨询IT运维部门',
        '新员工入职满一年即可享受5天带薪年假，年假当年有效。'
    ],
    metadatas=[
        {'catagory':'考勤'},
        {'catagory':'财务'},
        {'catagory':'IT'},
        {'catagory':'考勤'}
    ]
)

query = '出差花钱了怎么找公司把钱要回来？'
results = collection.query(
    query_texts=[query],
    n_results=2,
)

print(f'提问：{query}\n')
for doc,meta,dist in zip(results['documents'][0],results['metadatas'][0],results['distances'][0]):
    print(f'距离：{dist:.4f}|标签：{meta}|文档：{doc}')