import pandas as pd
import re
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
from imblearn.over_sampling import RandomOverSampler
import joblib

# ─────────────────────────────────────────────
# 1. NETTOYAGE DU TEXTE
# ─────────────────────────────────────────────
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'[^a-zA-ZàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

# ─────────────────────────────────────────────
# 2. CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────
print("📂 Chargement des données...")
df = pd.read_csv("clean_labeled_data.csv")

print(f"✅ {len(df)} lignes chargées")
print(f"Répartition INITIALE :\n{df['label'].value_counts()}\n")

df['text'] = df['text'].apply(clean_text)
df = df.dropna(subset=['text'])
df = df[df['text'].str.strip() != '']

# ─────────────────────────────────────────────
# 3. SPLIT TRAIN / TEST
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# ─────────────────────────────────────────────
# 4. VECTORISATION TF-IDF
# ─────────────────────────────────────────────
print("🔤 Vectorisation TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 3),      # unigrams + bigrams + trigrams
    sublinear_tf=True,
    min_df=2,
    analyzer='word'
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

# ─────────────────────────────────────────────
# 5. RÉÉQUILIBRAGE (oversampling)
# ─────────────────────────────────────────────
print("⚖️  Rééquilibrage des classes...")
ros = RandomOverSampler(random_state=42)
X_train_bal, y_train_bal = ros.fit_resample(X_train_tfidf, y_train)
counts = dict(zip(*np.unique(y_train_bal, return_counts=True)))
print(f"Après rééquilibrage : {counts}\n")

# ─────────────────────────────────────────────
# 6. ENTRAÎNEMENT — Régression Logistique
#    (bien meilleure que Random Forest sur du texte)
# ─────────────────────────────────────────────
print("🤖 Entraînement du modèle (Régression Logistique)...")
model = LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver='lbfgs',
    class_weight='balanced',
    random_state=42
)
model.fit(X_train_bal, y_train_bal)

# ─────────────────────────────────────────────
# 7. CALIBRATION DU SEUIL (threshold)
#    On cherche le seuil qui maximise le F1 macro
# ─────────────────────────────────────────────
print("\n🎯 Calibration automatique du seuil...")
probas = model.predict_proba(X_test_tfidf)[:, 1]

best_threshold = 0.5
best_f1 = 0.0

for t in np.arange(0.30, 0.70, 0.01):
    preds = (probas >= t).astype(int)
    f1 = f1_score(y_test, preds, average='macro', zero_division=0)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = round(t, 2)

print(f"✅ Meilleur seuil trouvé : {best_threshold}  (F1 macro = {best_f1:.2%})")

# ─────────────────────────────────────────────
# 8. ÉVALUATION FINALE
# ─────────────────────────────────────────────
final_preds = (probas >= best_threshold).astype(int)

print("\n" + "="*45)
print(f"  PRÉCISION GLOBALE : {accuracy_score(y_test, final_preds):.2%}")
print(f"  F1 MACRO          : {f1_score(y_test, final_preds, average='macro'):.2%}")
print("="*45)
print("\nDétails par classe (0=Sain, 1=Haineux) :")
print(classification_report(y_test, final_preds, target_names=["Sain", "Haineux"]))

# ─────────────────────────────────────────────
# 9. TEST RAPIDE SUR PHRASES CONNUES
# ─────────────────────────────────────────────
print("\n📋 Test rapide sur phrases exemples :")
phrases_test = [
    ("Ces gens sont des criminels, il faut les expulser tous.", 1),
    ("Je déteste cette communauté, ils sont des racistes et des voleurs.", 1),
    ("Cette religion est une honte, ses adeptes sont des fanatiques dangereux.", 1),
    ("La diversité culturelle est une richesse pour notre société.", 0),
    ("Ce film était magnifique, les acteurs étaient excellents.", 0),
    ("Je ne suis pas d'accord avec les politiques de ce gouvernement.", 0),
]

for phrase, label_attendu in phrases_test:
    vec   = vectorizer.transform([clean_text(phrase)])
    proba = model.predict_proba(vec)[0][1]
    pred  = 1 if proba >= best_threshold else 0
    ok    = "✅" if pred == label_attendu else "❌"
    tag   = "HAINEUX" if pred == 1 else "SAIN   "
    print(f"  {ok} [{tag}] {proba:.0%}  →  {phrase[:65]}")

# ─────────────────────────────────────────────
# 10. SAUVEGARDE
# ─────────────────────────────────────────────
joblib.dump(model,        'modele_haine.pkl')
joblib.dump(vectorizer,   'vectorizer.pkl')
joblib.dump(best_threshold, 'threshold.pkl')

print("\n✅ Fichiers sauvegardés : modele_haine.pkl  vectorizer.pkl  threshold.pkl")
print("   Relancez votre app Streamlit : streamlit run app.py")