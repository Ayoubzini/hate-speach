import joblib

model = joblib.load('modele_haine.pkl')
vectorizer = joblib.load('vectorizer.pkl')
threshold = joblib.load('threshold.pkl')  # Load the threshold

def predire_phrase(phrase):
    phrase_tfidf = vectorizer.transform([phrase])
    proba = model.predict_proba(phrase_tfidf)[0][1]  # probability of hate
    prediction = 1 if proba >= threshold else 0
    
    if prediction == 1:
        return f"ATTENTION : Message haineux détecté (Confiance: {proba:.2%})"
    else:
        return f"MESSAGE SAIN (Confiance: {(1-proba):.2%})"