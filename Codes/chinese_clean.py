import pandas as pd
import re
import os
from datasketch import MinHash, MinHashLSH
import emoji
import jieba

def weibo_special_clean(text):
    if not isinstance(text, str):
        return None
    text = re.sub(r'\u200b', '', text)
    text = re.sub(r'【.*?】', '', text)
    text = re.sub(r'♀|♂', '', text)
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'#.*?#', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    text = emoji.replace_emoji(text, '')
    return text.strip()

input_file = "YOUR_INPUT_FILE_PATH"
output_dir = "YOUR_OUTPUT_DIR_PATH"
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, 'text_cleaned.csv')

try:
    df = pd.read_excel(input_file)
    original_count = len(df)
except FileNotFoundError:
    raise FileNotFoundError(f"Input file not found: {input_file}")

text_column = 'content'
if text_column not in df.columns:
    raise ValueError(f"Column '{text_column}' not found in data, please check column names")
df[text_column] = df[text_column].fillna('')
df = df[df[text_column].str.strip() != '']

df['cleaned_text'] = df[text_column].apply(weibo_special_clean)
df = df.dropna(subset=['cleaned_text'])

df = df.drop_duplicates(subset=['cleaned_text'])

lsh = MinHashLSH(threshold=0.95, num_perm=128)
minhashes = {}

for idx, text in df['cleaned_text'].items():
    m = MinHash(num_perm=128)
    for word in jieba.cut(text):
        m.update(word.encode('utf8'))
    lsh.insert(str(idx), m)
    minhashes[str(idx)] = m

duplicates = set()
for idx in minhashes:
    if idx in duplicates:
        continue
    similar = lsh.query(minhashes[idx])
    if len(similar) > 1:
        duplicates.update(similar[1:])

df_deduplicated = df[~df.index.astype(str).isin(duplicates)]

try:
    df_deduplicated.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"Cleaned and deduplicated data saved to: {output_file}")
    print(f"Original record count: {original_count}")
    print(f"Exact deduplication record count: {len(df)}")
    print(f"Approximate deduplication record count: {len(df_deduplicated)}")
except PermissionError:
    raise PermissionError(f"Cannot write to file: {output_file}, please check permissions or path")