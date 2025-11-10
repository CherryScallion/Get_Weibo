import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, AutoTokenizer, AutoModelForSequenceClassification, Trainer
from scipy.stats import spearmanr
import statsmodels.api as sm
import logging
import re
import emoji
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logging.info(f"使用设备: {device}")

LTO_MODEL_PATH = 'YOUR_LTO_MODEL_PATH'
SENTIMENT_MODEL_PATH = 'YOUR_SENTIMENT_MODEL_PATH'
DATA_FILE_PATH = "YOUR_DATA_FILE_PATH"
RESULT_FILE_PATH = "YOUR_RESULT_FILE_PATH"

def clean_text(text, remove_stopwords=False, keep_punctuation=True):
    if not isinstance(text, str):
        return None
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    text = re.sub(r'@[^\s]+', '', text)
    text = ''.join([c for c in text if c not in emoji.EMOJI_DATA])
    if keep_punctuation:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9.,?!，。？！]', ' ', text)
    else:
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
    return text if text else None

class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.encodings['input_ids'])

def encode_texts(texts, tokenizer, max_length=512):
    return tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors='pt')

def predict_labels(model_path, texts, tokenizer, model, task='prediction'):
    try:
        encodings = encode_texts(texts, tokenizer)
        dataset = TweetDataset(encodings)
        trainer = Trainer(model=model)
        predictions = trainer.predict(dataset)
        pred_labels = predictions.predictions.argmax(-1)
        logging.info(f"{task} label prediction complete, prediction distribution: {pd.Series(pred_labels).value_counts().to_dict()}")
        return pred_labels
    except Exception as e:
        logging.error(f"Error predicting {task}: {e}")
        return []

def regression_and_correlation_multinomial(X, y, label_name):
    X = sm.add_constant(X)
    model = sm.MNLogit(y, X)
    result = model.fit(disp=False)
    print(f"{label_name} - Multinomial Logistic Regression Results:")
    print(result.summary())
    for i, cat in enumerate(result.model.endog_names[1:]):
        coef = result.params.iloc[i, 1]
        p_value = result.pvalues.iloc[i, 1]
        print(f"  Category {i+1} (relative to baseline category 0): LTO coefficient={coef:.4f}, p-value={p_value:.4f}")
    return result

def main():
    try:
        data = pd.read_excel(DATA_FILE_PATH)
        logging.info(f"Successfully loaded data file: {DATA_FILE_PATH}")
    except Exception as e:
        logging.error(f"Failed to load data file: {e}")
        return

    data['text'] = [clean_text(str(t)) for t in tqdm(data['text'], desc="Cleaning text")]
    data = data.dropna(subset=['text'])
    all_texts = data['text'].tolist()
    logging.info(f"Processed text count: {len(all_texts)}")

    lto_tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    lto_model = BertForSequenceClassification.from_pretrained(LTO_MODEL_PATH, num_labels=2).to(device)
    lto_labels = predict_labels(LTO_MODEL_PATH, all_texts, lto_tokenizer, lto_model, task='LTO')
    if len(lto_labels) != len(all_texts):
        logging.error(f"LTO label length ({len(lto_labels)}) does not match text length ({len(all_texts)})")
        return
    data['long_term_orientation'] = lto_labels

    sentiment_tokenizer = AutoTokenizer.from_pretrained('bert-base-chinese')
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_PATH, num_labels=3).to(device)
    sentiment_labels = predict_labels(SENTIMENT_MODEL_PATH, all_texts, sentiment_tokenizer, sentiment_model, task='sentiment')
    if len(sentiment_labels) != len(all_texts):
        logging.error(f"Sentiment label length ({len(sentiment_labels)}) does not match text length ({len(all_texts)})")
        return
    data['sentiment'] = sentiment_labels

    data['positive'] = (data['sentiment'] == 2).astype(int)
    data['neutral'] = (data['sentiment'] == 1).astype(int)
    data['negative'] = (data['sentiment'] == 0).astype(int)

    data.to_excel(RESULT_FILE_PATH, index=False)
    logging.info(f"Prediction results saved to: {RESULT_FILE_PATH}")

    X = data[['long_term_orientation']].values
    regression_and_correlation_multinomial(X, data['sentiment'].values, "AI Attitude (Three Classes)")

if __name__ == "__main__":
    main()