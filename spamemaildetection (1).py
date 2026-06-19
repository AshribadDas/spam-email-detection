# -*- coding: utf-8 -*-
"""spamemaildetection.ipynb

Original file is located at
    https://colab.research.google.com/drive/1h-mbrawBm3XBKH3r4hsvpwMUfHvsu29G
"""

from google.colab import files
uploaded = files.upload()

# Core
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# ML utilities
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

df = pd.read_csv("email.csv")
df.head()

df.info()
df['Category'].value_counts()

# Remove nulls
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Ensure text is string
df['Message'] = df['Message'].astype(str)

print("Dataset shape after cleaning:", df.shape)

# Encode labels
df['Category'] = df['Category'].map({
    'spam': 0,
    'ham': 1
})

df.info()
df['Category'].value_counts()

# 1. Encode labels again (safe even if already encoded)
df['Category'] = df['Category'].map({
    'spam': 0,
    'ham': 1,
    0: 0,
    1: 1
})

# 2. FORCE remove any NaN labels
df = df[df['Category'].notna()]

# 3. FORCE integer dtype
df['Category'] = df['Category'].astype(int)

# 4. FINAL verification (must pass)
print("NaN count in Category:", df['Category'].isna().sum())
print(df['Category'].value_counts())
print(df.dtypes)

from sklearn.model_selection import train_test_split

X = df['Message']
y = df['Category']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train distribution:\n", y_train.value_counts())
print("\nTest distribution:\n", y_test.value_counts())

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000,
    binary=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
import pandas as pd

models = {
    "GaussianNB": GaussianNB(),
    "BernoulliNB": BernoulliNB(),
    "MultinomialNB": MultinomialNB(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "ExtraTreesClassifier": ExtraTreesClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),
    "RandomForestClassifier": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),
    "XGBClassifier": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for name, model in models.items():

    # GaussianNB cannot handle sparse matrices
    if name == "GaussianNB":
        X_used = X_train_tfidf.toarray()
    else:
        X_used = X_train_tfidf

    acc_cv = cross_val_score(
        model,
        X_used,
        y_train,
        cv=cv,
        scoring="accuracy"
    ).mean()

    prec_cv = cross_val_score(
        model,
        X_used,
        y_train,
        cv=cv,
        scoring="precision"
    ).mean()

    results.append({
        "Algorithm": name,
        "Accuracy_CV": acc_cv,
        "Precision_CV": prec_cv
    })

results_df = pd.DataFrame(results)
results_df.sort_values(by="Precision_CV", ascending=False)

best_model_name = results_df.sort_values(
    by="Precision_CV",
    ascending=False
).iloc[0]["Algorithm"]

print("Selected Final Model:", best_model_name)

# =====================================
# FINAL MODEL TRAINING & EVALUATION
# (Logistic Regression)
# =====================================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Define final Logistic Regression model
final_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    n_jobs=-1
)

# 2. Train the model
final_model.fit(X_train_tfidf, y_train)

# 3. Predict on test data
y_pred = final_model.predict(X_test_tfidf)

# 4. Print evaluation metrics
print("Final Model: Logistic Regression\n")

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 5. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix – Logistic Regression")
plt.show()

def predict_email(text):
    text_vec = vectorizer.transform([text])
    pred = final_model.predict(text_vec)[0]
    return "Spam" if pred == 0 else "Ham"

import joblib

joblib.dump(final_model, "spam_classifier_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully.")

from google.colab import files
files.download("spam_classifier_model.pkl")
files.download("tfidf_vectorizer.pkl")

assert df['Category'].isna().sum() == 0
assert X_train_tfidf.shape[0] == y_train.shape[0]

print("All checks passed ✔")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Build Neural Network
tf_model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_tfidf.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

tf_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision()]
)

tf_model.summary()

history = tf_model.fit(
    X_train_tfidf.toarray(),
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

tf_model.evaluate(X_test_tfidf.toarray(), y_test)

tf_model.save("spamemaildetection_tf_model.keras")

import tensorflow as tf

loaded_tf_model = tf.keras.models.load_model(
    "spamemaildetection_tf_model.keras"
)

loaded_tf_model.evaluate(X_test_tfidf.toarray(), y_test)

tf_model = tf.keras.models.load_model(
    "spamemaildetection_tf_model.keras"
)

# ============================
# INTERACTIVE SPAM CHECK (COLAB)
# ============================

def check_email_spam():
    print("📧 Enter the email text below (press Enter when done):\n")
    email_text = input()

    if email_text.strip() == "":
        print("⚠️ No text entered.")
        return

    # Vectorize
    vec = vectorizer.transform([email_text])

    # Predict using final ML model (Logistic Regression)
    prediction = final_model.predict(vec)[0]

    if prediction == 0:
        print("\n🚫 RESULT: This email is SPAM")
    else:
        print("\n✅ RESULT: This email is NOT SPAM (HAM)")


# Call the function
check_email_spam()

def check_email_spam_tf():
    print("📧 Enter the email text:\n")
    email_text = input()

    vec = vectorizer.transform([email_text]).toarray()
    prob = tf_model.predict(vec)[0][0]

    if prob < 0.5:
        print(f"\n🚫 SPAM (confidence={1-prob:.2f})")
    else:
        print(f"\n✅ NOT SPAM (confidence={prob:.2f})")

check_email_spam_tf()

from google.colab import files

files.download("spamemaildetection_tf_model.keras")

!pip install streamlit pyngrok

import streamlit as st
print("Streamlit installed successfully")

# Commented out IPython magic to ensure Python compatibility.
# %%writefile application.py
# import streamlit as st
# import joblib
# import tensorflow as tf
# 
# # Load models
# vectorizer = joblib.load("tfidf_vectorizer.pkl")
# ml_model = joblib.load("spam_classifier_model.pkl")
# tf_model = tf.keras.models.load_model("spamemaildetection_tf_model.keras")
# 
# st.set_page_config(page_title="Spam Email Detection", page_icon="📧")
# 
# st.title("📧 Spam Email Detection System")
# st.write("Check whether an email is Spam or Not Spam")
# 
# email_text = st.text_area("Enter the email text", height=200)
# 
# model_choice = st.radio(
#     "Choose model",
#     ["Logistic Regression (ML)", "Neural Network (TensorFlow)"]
# )
# 
# if st.button("Predict"):
#     if email_text.strip() == "":
#         st.warning("Please enter some text")
#     else:
#         vec = vectorizer.transform([email_text])
# 
#         if model_choice == "Logistic Regression (ML)":
#             prediction = ml_model.predict(vec)[0]
#         else:
#             prob = tf_model.predict(vec.toarray())[0][0]
#             prediction = 1 if prob >= 0.5 else 0
# 
#         if prediction == 0:
#             st.error("🚫 SPAM EMAIL")
#         else:
#             st.success("✅ NOT SPAM (HAM)")
#

!ls
