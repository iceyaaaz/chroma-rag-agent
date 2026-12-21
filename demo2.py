import chromadb

client = chromadb.PersistentClient(path='./chromadb_db')

collection = client.get_or_create_collection(name='company_docs')

collection.upsert(
    ids=['doc1','doc2','doc3','doc4'],
    documents=[
        'employees must submit leave requests 1 dat in anvance.',
        'annual leave can be carried over to next year',
        'reset your wifi password by contacting the it heledesk.',
        'laptops are replaced every 3 years for all engineers.'
    ],
    metadatas=[
        {'department':'hr','year':2023},
        {'department':'hr','year':2025},
        {'department':'it','year':2024},
        {'department':'it','year':2026}
    ]
)

results = collection.query(
    query_texts=['vacation days'],
    n_results=2,
    where={'department':'hr'}
)

docs = results['documents'][0]
metas = results['metadatas'][0]
dists = results['distances'][0]

for doc,meta,dist in zip(docs,metas,dists):
    print(f'距离：{dist:.4f}|标签：{meta}|文档：{doc}')