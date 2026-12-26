# import os
# # 必须在 import 之前设置国内镜像，防止下载 BGE 模型超时
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# import pymupdf
# import chromadb
# from chromadb.utils import embedding_functions
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from openai import OpenAI


# # ========== 模块 1：PDF 文本清洗（解决 PDF 排版假换行） ==========
# def clean_pdf_text(text):
#     """清洗 PDF 抽取的文本：替换特殊空格，合并被 A4 纸右边界折断的假换行"""
#     text = text.replace("\xa0", " ").strip()
#     # 按行拆开，顺手过滤掉纯空行
#     lines = [line.strip() for line in text.split("\n") if line.strip()]

#     merged = []
#     for line in lines:
#         # 如果上一行很长（撞到纸右边）且不是句末标点结尾，说明话没说完，拼回上一行
#         if merged and len(merged[-1]) >= 30 and not merged[-1].endswith(("。", "！", "？")):
#             merged[-1] += line
#         else:
#             merged.append(line)
#     return "\n".join(merged)


# # ========== 模块 2：批量解析 docs/ 下的所有 PDF 并智能切分入库 ==========
# def load_pdfs_to_chroma(docs_dir, collection):
#     """遍历文件夹下所有 PDF，逐页清洗、智能切分，连同文件名与页码一起存入 Chroma"""
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=200,
#         chunk_overlap=30,
#         separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
#     )

#     all_ids = []
#     all_docs = []
#     all_metas = []

#     # 遍历 docs 文件夹里的每一个文件
#     for filename in os.listdir(docs_dir):
#         if not filename.endswith(".pdf"):
#             continue  # 跳过非 PDF 文件

#         file_path = os.path.join(docs_dir, filename)#os.path.join("a", "b") 就是按顺序把 "a" 拼在 "b"
#         with pymupdf.open(file_path) as doc:
#             for page_num, page in enumerate(doc, start=1):
#                 clean_text = clean_pdf_text(page.get_text("text"))
#                 chunks = splitter.split_text(clean_text)

#                 for idx, chunk in enumerate(chunks):
#                     # 生成全局唯一 ID，例如：员工手册_2026.pdf_p2_c0
#                     all_ids.append(f"{filename}_p{page_num}_c{idx}")
#                     all_docs.append(chunk)
#                     # 记录出处标签：文件名 + 页码，用于回答溯源！
#                     all_metas.append({"source": filename, "page": page_num})

#     # 一次性批量写入 Chroma（ids、documents、metadatas 严格一一对应！）
#     collection.upsert(ids=all_ids, documents=all_docs, metadatas=all_metas)
#     print(f"✅ 知识库加载完成！共解析并入库 {len(all_docs)} 个高质量片段。")


# # ========== 模块 3：初始化 Chroma 与 DeepSeek ==========
# print("⏳ 正在加载本地 BGE 中文向量模型，请稍候...")
# zh_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
#     model_name="BAAI/bge-small-zh-v1.5"
# )
# chroma_client = chromadb.PersistentClient(path="./chromadb_db")
# # 新建一张专门存 PDF 知识库的表，避免和 v1.0 旧的 txt 片段混在一起
# collection = chroma_client.get_or_create_collection(
#     name="company_pdf_kb",
#     embedding_function=zh_ef,
#     metadata={"hnsw:space": "cosine"}
# )

# load_pdfs_to_chroma("docs", collection)
#                     # ↑ 这个 "docs" 会被填进 docs_dir 这个格子.for filename in os.listdir(docs_dir):

# llm_client = OpenAI(
#     api_key=os.environ["DEEPSEEK_API_KEY"],
#     base_url="https://api.deepseek.com"
# )


# # ========== 模块 4：带“来源页码溯源”的 RAG 问答核心 ==========
# def ask_rag(question):
#     # [R - 检索] 查出最相关的 3 个片段（含文档内容、元数据标签、余弦距离）
#     results = collection.query(query_texts=[question], n_results=3)
#     retrieved_docs = results["documents"][0]
#     retrieved_metas = results["metadatas"][0]
#     distances = results["distances"][0]

#     print("\n🔍 [Chroma 检索到的知识片段]")
#     context_parts = []
#     for i, (doc, meta, dist) in enumerate(zip(retrieved_docs, retrieved_metas, distances), start=1):
#         source_tag = f"{meta['source']} 第{meta['page']}页"
#         print(f"  片段{i} | 距离: {dist:.4f} | 来源: {source_tag}")
#         print(f"    {doc.strip()}")
#         # 把出处一起拼进发给 DeepSeek 的参考资料里！
#         context_parts.append(f"【来源：{source_tag}】\n{doc}")

#     # [A - 增强] 拼接带出处的参考资料
#     context = "\n---\n".join(context_parts)
#     prompt = f"""请严格且仅根据以下【参考资料】回答用户的【问题】。
# 要求：
# 1. 如果参考资料中没有相关信息，请直接回答“抱歉，知识库中暂未找到相关规定”，严禁编造！
# 2. 回答结尾必须用括号标明你所依据的来源文件名和页码，例如：（来源：员工手册_2026.pdf 第2页）。

# 【参考资料】
# {context}

# 【问题】
# {question}
# """

#     # [G - 生成] 调用 DeepSeek 严谨作答
#     response = llm_client.chat.completions.create(
#         model="deepseek-chat",
#         messages=[
#             {"role": "system", "content": "你是一个严谨、专业的企业内部知识库助手。"},
#             {"role": "user", "content": prompt}
#         ],
#         temperature=0.1
#     )
#     return response.choices[0].message.content


# # ========== 模块 5：交互式问答循环 ==========
# print("\n🤖 企业多文档 PDF 知识库助手 (v2.0) 已启动！")
# while True:
#     user_q = input("\n请输入你的问题（输入 exit 退出）：")
#     if user_q.strip().lower() == "exit":
#         print("已退出知识库助手。")
#         break
#     answer = ask_rag(user_q)
#     print(f"\n💡 [DeepSeek 回答]：\n{answer}")