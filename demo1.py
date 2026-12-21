import chromadb

client = chromadb.Client()

collection = client.create_collection(name='my_first_collection')

collection.add(
    ids=['doc1','doc2','doc3'],
    documents=[
        'apple is a sweet red fruit',
        'dogs are loyal pets that love to play.',
        'python is popular programming language.'
    ]
)

results = collection.query(
    query_texts=['puppy'],
    n_results=2
)
print(results)