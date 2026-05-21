import os
import re
import pickle
import nltk
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from wordcloud import WordCloud
nltk.download('stopwords')
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("visuals", exist_ok=True)
train_df = pd.read_csv("dataset/fnn_train.csv")
dev_df = pd.read_csv("dataset/fnn_dev.csv")
test_df = pd.read_csv("dataset/fnn_test.csv")
train_df['clean_text'] = (
    train_df['fullText_based_content']
    .fillna(train_df['statement'])
    .fillna('')
)
dev_df['clean_text'] = (
    dev_df['fullText_based_content']
    .fillna(dev_df['statement'])
    .fillna('')
)
test_df['clean_text'] = (
    test_df['fullText_based_content']
    .fillna(test_df['statement'])
    .fillna('')
)
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]
    return " ".join(words)
train_df['clean_text'] = train_df['clean_text'].apply(clean_text)
dev_df['clean_text'] = dev_df['clean_text'].apply(clean_text)
test_df['clean_text'] = test_df['clean_text'].apply(clean_text)
vectorizer = TfidfVectorizer(max_features=3000)
X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test = vectorizer.transform(test_df['clean_text'])
le = LabelEncoder()
y_train = le.fit_transform(train_df['label_fnn'])
y_test = le.transform(test_df['label_fnn'])
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
pickle.dump(
    lr_model,
    open("models/lr_model.pkl", "wb")
)
pickle.dump(
    vectorizer,
    open("models/vectorizer.pkl", "wb")
)
comparison = pd.DataFrame({
    'Model': [
        'Logistic Regression',
        'Naive Bayes',
        'Random Forest'
    ],
    'Accuracy': [
        lr_acc,
        nb_acc,
        rf_acc
    ]
})
comparison.to_csv(
    "outputs/accuracy_comparison.csv",
    index=False
)
print(comparison)
cm = confusion_matrix(y_test, lr_pred)
plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)
plt.title("Confusion Matrix")
plt.savefig(
    "visuals/confusion_matrix.png"
)
plt.close()
y_prob = lr_model.predict_proba(X_test)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(7,5))
plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.2f}"
)
plt.plot([0,1],[0,1],'--')
plt.legend()
plt.title("ROC Curve")
plt.savefig(
    "visuals/roc_curve.png"
)
plt.close()
print("Project completed successfully!")