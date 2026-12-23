import pymupdf

# 1. 打开真实 PDF 文件（with 语句能保证读完后自动关闭文件，释放内存）
with pymupdf.open("docs/员工手册_2026.pdf") as doc:
    print(f"打开成功！这份 PDF 一共有 {len(doc)} 页\n")

    # 2. 逐页遍历 PDF，start=1 让页码从“第 1 页”开始数（而不是电脑习惯的 0）
    for page_num, page in enumerate(doc, start=1):
        # 3. 抽取当前页的纯文本，并把 PDF 常见的特殊空格 \xa0 清洗成普通空格
        text = page.get_text("text").replace("\xa0", " ").strip()

        print(f"====== 第 {page_num} 页（共 {len(text)} 字）======")
        print(text)
        print()