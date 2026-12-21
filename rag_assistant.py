import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# ========== 模块 1：文本切分函数（Chunking） ==========
def split_text(text,chunk_size=100,overlap=20):
    """把长文档按固定字数切成小段，短语段之间保留overlap个字的重叠"""
    chunks=[]
    start=0
    while start < len(text):
        end=start+chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += chunk_size - overlap
    return chunks
# ========== 模块 2：读取文档 → 切分 → 存入 Chroma ==========
with open('handbook.txt','r',encoding='utf-8') as f:
    raw_text = f.read()

chunks = split_text(raw_text,chunk_size=100,overlap=20)
print(f'原文档长度：{len(raw_text)}，切分成{len(chunks)}段，每段长度约为100字。')

zh_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name='BAAI/bge-small-zh-v1.5'
)
chromadb_client = chromadb.PersistentClient(path='./chromadb_db')
collection = chromadb_client.get_or_create_collection(
    name='handbook_rag',
    embedding_function=zh_ef,
    metadata={'hnsw:space':'cosine'}
)
ids = [f'chunk{i}' for i in range(len(chunks))]
collection.upsert(ids=ids,documents=chunks)
# ========== 模块 3：连接 DeepSeek 大模型 ==========
llm_client = OpenAI(
    api_key = os.environ['DEEPSEEK_API_KEY'],
    base_url = 'https://api.deepseek.com'
)
# ========== 模块 4：RAG 核心问答函数 ==========
def ask_rag(question):
    results = collection.query(query_texts=[question],n_results=2)
    retrieved_docs = results['documents'][0]
    distances = results['distances'][0]

    print('\n[Chroma 帮你找到的书页]')
    for i,(doc,dist) in enumerate(zip(retrieved_docs,distances)):
        print(f'第{i+1}页，距离：{dist:.4f}，内容：{doc.strip()}')

    context = '\n---\n'.join(retrieved_docs)
    prompt = f'''请严格根据以下【参考资料】回答用户的【问题】。
    如果参考资料中没有答案，请回答“抱歉，我无法回答这个问题。”，不要编造答案。
    【参考资料】：
    {context}
    【问题】：
    {question}
    '''

    response = llm_client.chat.completions.create(
        model='deepseek-chat',
        messages=[
            {'role':'system','content':'你是一个严谨，有好的公司行政知识助手。'},
            {'role':'user','content':prompt}
        ],
        temperature=0.1
    )
    return response.choices[0].message.content

print('知识库问答助手已启动！')
while True:
    user_q = input('\n请输入问题（输入“exit”退出）：')
    if user_q.strip().lower() == 'exit':
        print('退出问答助手。')
        break
    answer = ask_rag(user_q)
    print(f'\n[deepseek 回答]\n{answer}')







