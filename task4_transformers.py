import time
import joblib
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

# =========================================================
# 1. DistilBERT Tokenizer Output (2 Sentences) & Pipelines (3 Sentences Each)
# =========================================================
model_checkpoint = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

print("=== 1A. DistilBERT Tokenizer Inspection (2 Sentences) ===")
sample_tok_sentences = [
    "My credit card was charged twice for invoice #1042!",
    "The mobile app crashes when exporting CSV reports.",
]

for idx, sent in enumerate(sample_tok_sentences, 1):
    encoded = tokenizer(sent)
    tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    print(f"Sentence {idx}: {sent}")
    print(f"Tokens:         {tokens}")
    print(f"Input IDs:      {encoded['input_ids']}")
    print(f"Attention Mask: {encoded['attention_mask']}\n")

print("=== 1B. Sentiment-Analysis Pipeline (3 Sentences) ===")
sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
)
sentiment_sentences = [
    "I love how fast your customer support team resolved my issue!",
    "The dashboard keeps crashing and wasting my entire morning.",
    "The new update works okay, though loading times are slightly slower.",
]
for s in sentiment_sentences:
    res = sentiment_pipe(s)[0]
    print(f"Text: {s} -> {res['label']} ({res['score']:.4f})")

print("\n=== 1C. Named Entity Recognition (NER) Pipeline (3 Sentences) ===")
ner_pipe = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple",
)
ner_sentences = [
    "Sarah Jenkins from Acme Corp reported a billing error in New York.",
    "Our AWS server in Mumbai went down after the Microsoft patch.",
    "Please contact Rahul Sharma at Google Cloud support regarding ticket 409.",
]
for s in ner_sentences:
    entities = [(e["word"], e["entity_group"], round(float(e["score"]), 3)) for e in ner_pipe(s)]
    print(f"Text: {s}\nEntities: {entities}\n")

# =========================================================
# 2. Fine-Tune distilbert-base-uncased with Trainer API (3 Epochs)
# =========================================================
train_df = pd.read_csv("task3_train.csv")
val_df = pd.read_csv("task3_val.csv")

labels = sorted(train_df["label"].unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for i, l in enumerate(labels)}

def prepare_hf_dataset(df):
    sub = pd.DataFrame({
        "text": df["clean_text"],
        "label": df["label"].map(label2id),
    })
    ds = Dataset.from_pandas(sub, preserve_index=False)
    return ds.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=128),
        batched=True,
    )

train_ds = prepare_hf_dataset(train_df)
val_ds = prepare_hf_dataset(val_df)

model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
)

def compute_metrics(eval_pred):
    logits, y_true = eval_pred
    y_pred = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }

training_args = TrainingArguments(
    output_dir="./tmp_task4_distilbert",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

print("=== 2. Fine-Tuning DistilBERT (3 Epochs) ===")
t0 = time.perf_counter()
trainer.train()
bert_train_time = time.perf_counter() - t0

bert_eval = trainer.evaluate(val_ds)
bert_acc = bert_eval["eval_accuracy"]
bert_f1 = bert_eval["eval_macro_f1"]

# Save fine-tuned model & tokenizer for FastAPI app.py
save_dir = "./saved_distilbert_task4"
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
print(f"\nSaved fine-tuned DistilBERT model to '{save_dir}'")

# =========================================================
# 3. Benchmark & Compare Against Task 3 TF-IDF Baseline
# =========================================================
tfidf_pipe = joblib.load("task3_tfidf_baseline.joblib")

t_base0 = time.perf_counter()
tfidf_pipe.fit(train_df["clean_text"], train_df["label"])
tfidf_train_time = time.perf_counter() - t_base0

tfidf_preds = tfidf_pipe.predict(val_df["clean_text"])
tfidf_acc = accuracy_score(val_df["label"], tfidf_preds)
tfidf_f1 = f1_score(val_df["label"], tfidf_preds, average="macro")

val_texts = val_df["clean_text"].tolist()

t_inf_base = time.perf_counter()
for text in val_texts:
    _ = tfidf_pipe.predict([text])
tfidf_inf_ms = ((time.perf_counter() - t_inf_base) / len(val_texts)) * 1000

bert_clf_pipe = pipeline("text-classification", model=save_dir, tokenizer=save_dir)
_ = bert_clf_pipe(val_texts[0])  # Warmup

t_inf_bert = time.perf_counter()
for text in val_texts:
    _ = bert_clf_pipe(text)
bert_inf_ms = ((time.perf_counter() - t_inf_bert) / len(val_texts)) * 1000

print("\n=== 3. Model Comparison Table ===")
print("| Model | Accuracy | Macro F1 | Training Time | Inference Time / Text |")
print("| :--- | :---: | :---: | :---: | :---: |")
print(f"| TF-IDF + LogisticRegression | {tfidf_acc:.2f} | {tfidf_f1:.2f} | {tfidf_train_time:.2f}s | {tfidf_inf_ms:.2f}ms |")
print(f"| DistilBERT Fine-Tuned | {bert_acc:.2f} | {bert_f1:.2f} | {bert_train_time:.2f}s | {bert_inf_ms:.2f}ms |")

# =========================================================
# 4. BERT (Encoder) vs. GPT (Decoder) — 5 Lines
# =========================================================
print("\n=== 4. BERT vs. GPT (5 Lines) ===")
bert_vs_gpt = [
    "1. BERT is an encoder-only transformer that reads text bidirectionally, capturing context from both left and right surrounding words simultaneously.",
    "2. GPT is a decoder-only transformer that processes text left-to-right using causal attention, optimized for predicting the next token.",
    "3. For customer feedback classification, I choose DistilBERT (an encoder) because categorizing intent requires understanding the full sentence at once rather than generating text.",
    "4. Bidirectional attention allows DistilBERT to accurately detect subtle cues like negation, double charges, or outage urgency.",
    "5. Additionally, DistilBERT is lightweight and fast enough on CPU to serve real-time classification predictions with low API latency.",
]
for line in bert_vs_gpt:
    print(line)