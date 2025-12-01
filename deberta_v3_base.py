!pip install spacy scikit-learn pandas
!pip install -q transformers datasets evaluate torch
!python -m spacy download en_core_web_sm

import os
import json
import pickle
import numpy as np
import pandas as pd
import spacy
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    DebertaV2Tokenizer,
    DebertaV2ForSequenceClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    Trainer,
    TrainingArguments)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)

from google.colab import drive
drive.mount('/content/drive')

for f in os.listdir():
    print(f)

# df_false = pd.read_csv('/content/drive/MyDrive/Fake.csv')
# df_true = pd.read_csv('/content/drive/MyDrive/True.csv')

# df_false["label"] = 0
# df_true["label"] = 1

# df = pd.concat([df_false, df_true])

df = pd.read_csv('/content/drive/MyDrive/cleaned_true_fake_news_fixed.csv')
df = df.rename(columns={'true': 'label'})

print(df.shape)
print(df.head())
print(df['label'].value_counts())

# tokenizing our title + text
df['title_and_text'] = " [TITLE] " + df['title_clean'] + " [ARTICLE] " + df['text_clean']

# Remove duplicate or near-duplicate texts
df['title_and_text'] = df['title_and_text'].str.strip()
df = df.drop_duplicates(subset=['title_and_text'])

X = df['title_and_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=123)

from sklearn.dummy import DummyClassifier

dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
print("Baseline Accuracy:", dummy.score(X_test, y_test))

tokenizer = DebertaV2Tokenizer.from_pretrained("microsoft/deberta-v3-small")
MAX_LENGTH = 256


def tokenize_text(text):
  return tokenizer(text, padding='max_length', truncation=True, max_length=MAX_LENGTH)

train_encodings = tokenizer(
    list(X_train),
    truncation=True,
    padding=True,
    max_length=MAX_LENGTH
)

test_encodings = tokenizer(
    list(X_test),
    truncation=True,
    padding=True,
    max_length=MAX_LENGTH
)

#pytorch dataset that returns input IDs, attention masks, and labels
#custom dataset class needed to feed encodings and labels to model
class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.to_numpy()

    def __getitem__(self, idx):
        # item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

# convert labels to lists
# y_train_list = list(y_train)
# y_test_list = list(y_test)

# create dataset objects
train_dataset = NewsDataset(train_encodings, y_train)
test_dataset = NewsDataset(test_encodings, y_test)

# load model
model = DebertaV2ForSequenceClassification.from_pretrained("microsoft/deberta-v3-small", num_labels=2)
#num labels being 2 means binary classification

# create dataLoaders
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8)

#optimizer
optimizer = AdamW(model.parameters(), lr=6.67e-6) # 2e-5 is a common learning rate for fine-tuning
num_epochs = 3  #change num as needed
total_steps = len(train_loader) * num_epochs # define num_epochs

#learning rate scheduler
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

for epoch in range(num_epochs):
    # training
    model.train()
    total_loss = 0
    for batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
        optimizer.zero_grad()
        # transfer batch data to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # forward pass
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()

        # backward pass & optimize
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

    avg_train_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}: Average Training Loss: {avg_train_loss:.4f}")

# evaluation
model.eval()
all_preds = []
all_labels = []
test_loss = 0
with torch.no_grad():
    for batch in tqdm(test_loader, desc="Evaluating"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        test_loss += loss.item()
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)

        all_preds.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

avg_test_loss = test_loss / len(test_loader)
print(f"Epoch {epoch+1}: Average Test Loss: {avg_test_loss:.4f}")

accuracy = accuracy_score(all_labels, all_preds)
report = classification_report(all_labels, all_preds)
print("--------------------")
print(f"Evaluation Accuracy: {accuracy:.4f}")
print("Classification Report:\n", report)
print("--------------------")

# save trained model
# torch.save(model.state_dict(), 'deberta_finetuned.pt')
model.save_pretrained('deberta_finetuned')
tokenizer.save_pretrained('deberta_finetuned')

# --- Save trained model and tokenizer to Google Drive ---

from google.colab import drive
import os

# Mount Google Drive
drive.mount('/content/drive')

# Path to save your model
save_path = "/content/drive/MyDrive/deberta_finetuned"
os.makedirs(save_path, exist_ok=True)  # create folder if it doesn't exist

# Move model to CPU (safe for saving)
model.to('cpu')

# Save model and tokenizer
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

# Verify saved files
print("Saved files in", save_path)
!ls -l /content/drive/MyDrive/deberta_finetuned

