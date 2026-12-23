import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

def clean_pdf_text(text):
    # 1. 把 PDF 里的特殊空格换普通空格，再按 "\n" 拆成一行一行的列表，并丢掉纯空行
    text = text.replace("\xa0", " ").strip()
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    merged = []  # 准备一个空列表，存放“修补好的干净行”

    # 2. 逐行判断：是“粘回上一行”，还是“另起新行”？
    for line in lines:
        if merged and len(merged[-1]) >= 30 and not merged[-1].endswith(("。", "！", "？")):
            merged[-1] += line   # 粘回上一行末尾！
        else:
            merged.append(line)  # 正常作为新的一行！

    # 3. 把修补好的所有行，用真正的 "\n" 重新拼成字符串返回
    return "\n".join(merged)

# 1. 只取出《员工手册_2026.pdf》的第 1 页来做切分实验（doc 像列表一样支持 [0] 下标取第 1 页）
with pymupdf.open("docs/员工手册_2026.pdf") as doc:
    page1_text = doc[0].get_text("text").replace("\xa0", " ").strip()

# 2. 初始化“中文递归字符切分器”
splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,       # 每块最大目标字数
    chunk_overlap=20,     # 相邻块保留约 20 字重叠
    separators=[          # 中文断点优先级（从高到低）
        "\n\n",           # 优先按大段落切
        "\n",             # 其次按换行（每一条制度）切
        "。", "！", "？", # 其次按完整中文句子结尾切
        "；", "，",       # 其次按中文分句切
        " ", ""           # 最后兜底硬切
    ]
)

# 3. 执行智能切分：返回的是一个字符串列表 ["块1", "块2", ...]
smart_chunks = splitter.split_text(page1_text)

print(f"第 1 页总字数：{len(page1_text)}，智能切分后共得到 {len(smart_chunks)} 块：\n")
for i, chunk in enumerate(smart_chunks, start=1):
    print(f"--- 块 {i}（{len(chunk)} 字）---")
    print(chunk)
    print()