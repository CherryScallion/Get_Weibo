import pandas as pd
import re

df = pd.read_excel(r"C:\Users\星珏\Desktop\py\中国推文数据\中国推文数据_清洗前.xlsx")
def count_english_words(text):
    if not isinstance(text, str):
        return 0
    english_words = re.findall(r'\b[a-zA-Z]+\b', text)
    return len(english_words)

threshold = 5
df_cleaned = df[df['text'].apply(lambda x: count_english_words(x) <= threshold)]

df_cleaned.to_excel(r"C:\Users\星珏\Desktop\py\中国推文数据\中国推文数据_清洗前.xlsx", index=False)