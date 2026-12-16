import random
import re
import zipfile
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

random.seed(42)
np.random.seed(42)

# =========================================================
# 1. Create & Clean a 360-Row Customer Feedback Dataset
# =========================================================
templates = {
    "Billing": [
        "My credit card was charged twice for my monthly subscription invoice #{id}!",
        "I need a refund because an unauthorized payment appeared on my account.",
        "Can you send me the tax receipt and billing statement for order #{id}?",
        "Why did my renewal price increase without any prior invoice notification?",
        "Please help me update my expired Visa card and apply my discount coupon.",
        "Our company account was suspended even though we paid the annual bill yesterday.",
        "Where can I download past PDF invoices from my billing dashboard?",
        "Overcharged by fifty dollars on plan #{id}, please fix this billing mistake.",
    ],
    "Technical Issue": [
        "The mobile app crashes immediately whenever I try to export reports to CSV.",
        "Our production dashboard is throwing HTTP 502 server errors since morning.",
        "File upload fails with a timeout error when attaching PDFs over 5MB.",
        "Search filters on the analytics page return blank results on Chrome.",
        "Webhook notifications are delayed by thirty minutes and breaking our sync.",
        "Dark mode toggle resets back to white background every time I refresh.",
        "Database connection failed during checkout and customers cannot place orders.",
        "Graphs on the performance screen fail to load after today's software update.",
    ],
    "Account Access": [
        "I am locked out of my admin profile and two-factor authentication codes fail.",
        "The password reset email never arrived in my inbox or spam folder.",
        "We suspect an unauthorized login from an unknown location on our workspace.",
        "Single sign-on SSO stopped working for our entire team after the update.",
        "How do I transfer workspace ownership and update my registered email address?",
        "Getting a permission denied error whenever I invite new team members.",
        "My account password was changed without permission and I cannot sign in.",
        "Need help resetting 2FA security settings after losing my old phone.",
    ],
    "Feature Request": [
        "Please add Slack integration so we receive automated daily summary alerts.",
        "It would be wonderful to schedule recurring weekly email analytics reports.",
        "Can you support custom brand color themes for embedded client dashboards?",
        "Requesting a bulk archive button to clean up old resolved support tickets.",
        "Adding keyboard shortcuts for quick navigation would save our team hours.",
        "We would love native dark theme support across all mobile and web screens.",
        "Please build an option to export charts directly into PowerPoint slides.",
        "Can you add multi-language translation support for international customers?",
    ],
}

modifiers = [
    "Please look into this soon.",
    "Thanks for your assistance!",
    "This is affecting our daily workflow.",
    "Urgent help appreciated.",
    "Let me know once resolved.",
    "Checking in on status.",
]

rows = []
for i in range(1, 361):
    label = random.choice(list(templates.keys()))
    sentence = random.choice(templates[label]).format(id=1000 + i)
    mod = random.choice(modifiers)
    rows.append({"text": f"{sentence} {mod}", "label": label})

df = pd.DataFrame(rows)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)  # Remove punctuation
    tokens = text.split()                    # Tokenise
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(clean_text)
df.to_csv("customer_feedback.csv", index=False)

print("=== 1. Dataset Summary ===")
print(f"Total rows: {len(df)} (Saved to 'customer_feedback.csv')")
print(df["label"].value_counts(), "\n")

# Stratified 80/20 Train-Validation Split (reused in Task 4)
train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["label"]
)
train_df.to_csv("task3_train.csv", index=False)
val_df.to_csv("task3_val.csv", index=False)

# =========================================================
# 2. Train TF-IDF + LogisticRegression Baseline
# =========================================================
tfidf_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])

tfidf_pipe.fit(train_df["clean_text"], train_df["label"])
tfidf_preds = tfidf_pipe.predict(val_df["clean_text"])

tfidf_acc = accuracy_score(val_df["label"], tfidf_preds)
tfidf_f1 = f1_score(val_df["label"], tfidf_preds, average="macro")
classes = list(tfidf_pipe.classes_)

print("=== 2. TF-IDF + LogisticRegression Baseline ===")
print(f"TF-IDF baseline: accuracy {tfidf_acc:.2f}, macro F1 {tfidf_f1:.2f}\n")
print("Confusion Matrix (Rows=True, Cols=Pred):")
print("Classes:", classes)
print(confusion_matrix(val_df["label"], tfidf_preds, labels=classes), "\n")

# Save baseline pipeline for Task 4 comparison
joblib.dump(tfidf_pipe, "task3_tfidf_baseline.joblib")

# =========================================================
# 3. Print Top 10 Most Important Words per Class
# =========================================================
print("=== 3. Top 10 Most Important Words / N-Grams per Class ===")
feature_names = np.array(tfidf_pipe.named_steps["tfidf"].get_feature_names_out())
coefs = tfidf_pipe.named_steps["clf"].coef_

for idx, class_name in enumerate(classes):
    top10_idx = np.argsort(coefs[idx])[-10:][::-1]
    top10_words = feature_names[top10_idx]
    print(f"{class_name:<16}: {', '.join(top10_words)}")
print()

# =========================================================
# 4. Load GloVe 50d Vectors via huggingface_hub (Pure NumPy)
# =========================================================
print("=== 4. GloVe Embeddings (50d) ===")
glove_zip = hf_hub_download(
    repo_id="stanfordnlp/glove",
    filename="glove.6B.zip",
)

words = []
vectors = []
with zipfile.ZipFile(glove_zip, "r") as zf:
    with zf.open("glove.6B.50d.txt") as f:
        for line in f:
            parts = line.decode("utf-8").rstrip().split(" ")
            if len(parts) == 51:
                words.append(parts[0])
                vectors.append(np.asarray(parts[1:], dtype=np.float32))

glove_matrix = np.vstack(vectors)
word2idx = {w: i for i, w in enumerate(words)}

# L2-normalize matrix for fast cosine similarity
norms = np.linalg.norm(glove_matrix, axis=1, keepdims=True)
normed_matrix = glove_matrix / np.maximum(norms, 1e-12)

def most_similar_by_vec(query_vec, topn=5, exclude=None):
    exclude = set(exclude or [])
    q_norm = query_vec / max(np.linalg.norm(query_vec), 1e-12)
    sims = normed_matrix @ q_norm
    best_indices = np.argsort(sims)[::-1]
    results = []
    for idx in best_indices:
        w = words[idx]
        if w not in exclude:
            results.append((w, float(sims[idx])))
            if len(results) == topn:
                break
    return results

for target in ["invoice", "server"]:
    vec = normed_matrix[word2idx[target]]
    neighbors = most_similar_by_vec(vec, topn=5, exclude=[target])
    formatted = ", ".join([f"{w} ({sim:.2f})" for w, sim in neighbors])
    print(f"5 nearest words to '{target}': {formatted}")

# Solve: king - man + woman
analogy_vec = (
    normed_matrix[word2idx["king"]]
    - normed_matrix[word2idx["man"]]
    + normed_matrix[word2idx["woman"]]
)
top_analogy = most_similar_by_vec(analogy_vec, topn=1, exclude=["king", "man", "woman"])[0]
print(f"king - man + woman -> {top_analogy[0]} (similarity: {top_analogy[1]:.3f})\n")

# =========================================================
# 5. Sentence Vectors (Averaged GloVe) vs. TF-IDF Accuracy
# =========================================================
def sentence_to_avg_vector(text, dim=50):
    tokens = text.split()
    vecs = [glove_matrix[word2idx[w]] for w in tokens if w in word2idx]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0)

X_train_glove = np.vstack([sentence_to_avg_vector(t) for t in train_df["clean_text"]])
X_val_glove = np.vstack([sentence_to_avg_vector(t) for t in val_df["clean_text"]])

glove_clf = LogisticRegression(max_iter=1000, random_state=42)
glove_clf.fit(X_train_glove, train_df["label"])
glove_preds = glove_clf.predict(X_val_glove)

glove_acc = accuracy_score(val_df["label"], glove_preds)
glove_f1 = f1_score(val_df["label"], glove_preds, average="macro")

print("=== 5. Sentence Embeddings vs. TF-IDF Comparison ===")
print(f"TF-IDF Features        -> Accuracy: {tfidf_acc:.2f}, Macro F1: {tfidf_f1:.2f}")
print(f"Averaged GloVe Vectors -> Accuracy: {glove_acc:.2f}, Macro F1: {glove_f1:.2f}")