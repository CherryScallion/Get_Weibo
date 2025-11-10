import pandas as pd
import re
import emoji
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
import torch
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from tqdm import tqdm
import os
from transformers import DataCollatorWithPadding
from imblearn.over_sampling import RandomOverSampler
from transformers import EarlyStoppingCallback

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

STOPWORDS_PATH = 'YOUR_STOPWORDS_PATH'
try:
    with open(STOPWORDS_PATH, 'r', encoding='utf-8') as f:
        STOPWORDS = list(set(line.strip() for line in f.readlines()))
    print(f"Successfully loaded stopwords: {len(STOPWORDS)} words")
except FileNotFoundError:
    print(f"Warning: Stopwords file not found at {STOPWORDS_PATH}, stopwords list is empty")
    STOPWORDS = []

def clean_text(text, remove_stopwords=False, keep_punctuation=True):
    if not isinstance(text, str):
        return None
    
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    text = re.sub(r'@[^\s]+', '', text)
    text = ''.join([c for c in text if c not in emoji.EMOJI_DATA])
    
    if keep_punctuation:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？]', ' ', text)
    else:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
    
    if remove_stopwords and 'STOPWORDS' in globals():
        words = text.split()
        words = [word for word in words if word not in STOPWORDS]
        text = ' '.join(words)
    
    return text if text else None

file_path = "YOUR_DATA_FILE_PATH"
try:
    data = pd.read_excel(file_path)
except FileNotFoundError:
    raise FileNotFoundError(f"Cannot load data file: {file_path}")

print("Column names:", data.columns.tolist())
if 'text' not in data.columns or 'label' not in data.columns:
    raise ValueError("Data file must contain 'text' and 'label' columns")

data['text'] = [clean_text(text, remove_stopwords=False, keep_punctuation=True) for text in tqdm(data['text'], desc="Cleaning text")]
data = data.dropna(subset=['text', 'label'])

data['label'] = data['label'].apply(lambda x: 0 if x == 0 else 1)
print(f"Label distribution:\n{data['label'].value_counts()}")

train_data, val_data = train_test_split(data, test_size=0.2, random_state=42, stratify=data['label'])

ros = RandomOverSampler(random_state=42)
train_texts, train_labels = ros.fit_resample(
    train_data['text'].values.reshape(-1, 1),
    train_data['label'].values.reshape(-1, 1)
)
train_texts = train_texts.flatten().tolist()
train_labels = train_labels.flatten().tolist()

val_texts = val_data['text'].tolist()
val_labels = val_data['label'].tolist()

tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')

def encode_texts(texts, tokenizer, max_length=512):
    return tokenizer(texts, truncation=True, padding=True, max_length=max_length)

train_encodings = encode_texts(train_texts, tokenizer)
val_encodings = encode_texts(val_texts, tokenizer)

class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = TweetDataset(train_encodings, train_labels)
val_dataset = TweetDataset(val_encodings, val_labels)

model = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)
model.to(device)

training_args = TrainingArguments(
    output_dir=r"E:\result",
    num_train_epochs=10,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    gradient_accumulation_steps=4,
    fp16=True,
    learning_rate=3e-5,
    warmup_steps=20,
    weight_decay=0.002,
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='eval_f1',
    greater_is_better=True,
    dataloader_num_workers=0 if os.name == 'nt' else 4,
    dataloader_pin_memory=True,
    lr_scheduler_type='cosine',
)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=lambda p: {
        'f1': f1_score(p.label_ids, np.argmax(p.predictions, axis=1)),
        'accuracy': accuracy_score(p.label_ids, np.argmax(p.predictions, axis=1)),
        'roc_auc': roc_auc_score(p.label_ids, p.predictions[:, 1]),
    },
    data_collator=data_collator,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

trainer.train()

eval_results = trainer.evaluate()
print(f"Validation F1 score: {eval_results['eval_f1']}")
print(f"Validation accuracy: {eval_results['eval_accuracy']}")
print(f"Validation ROC AUC: {eval_results['eval_roc_auc']}")

model.save_pretrained('./long_term_orientation_model_cn1')
tokenizer.save_pretrained('./long_term_orientation_model_cn1')