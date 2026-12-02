import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from imblearn.over_sampling import RandomOverSampler  # pip install imbalanced-learn
import joblib
import numpy as np

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'[^a-zA-ZàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

print("Chargement des données...")
df = pd.read_csv("clean_labeled_data.csv")

print("Nettoyage du texte...")
df['text'] = df['text'].apply(clean_text)
df = df.dropna(subset=['text'])
df = df[df['text'].str.strip() != '']

print(f"Répartition AVANT équilibrage :\n{df['label'].value_counts()}\n")

# Split BEFORE resampling to avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# Vectorize
print("Vectorisation TF-IDF...")
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Oversample the minority class ONLY on train data
print("Rééquilibrage de la classe 0 (messages sains)...")
ros = RandomOverSampler(random_state=42)
X_train_balanced, y_train_balanced = ros.fit_resample(X_train_tfidf, y_train)
print(f"Répartition APRÈS équilibrage : {dict(zip(*np.unique(y_train_balanced, return_counts=True)))}")

# Train with balanced data
print("Entraînement Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',  # Double protection
    n_jobs=-1
)
model.fit(X_train_balanced, y_train_balanced)

# Evaluate with a LOWER threshold (0.3 instead of default 0.5)
# This makes the model less aggressive about classifying as "hate"
probas = model.predict_proba(X_test_tfidf)[:, 1]
threshold = 0.3
predictions = (probas >= threshold).astype(int)

print("\n" + "="*40)
print(f"PRÉCISION GLOBALE : {accuracy_score(y_test, predictions):.2%}")
print(f"F1 MACRO (métrique principale) : {f1_score(y_test, predictions, average='macro'):.2%}")
print("="*40)
print("\nDétails (0=Sain, 1=Haineux) :")
print(classification_report(y_test, predictions))

# Save model + threshold together
joblib.dump(model, 'modele_haine.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
joblib.dump(threshold, 'threshold.pkl')  # Save threshold too!
print("\nModèle, Vectorizer et Seuil sauvegardés avec succès !")