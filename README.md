# HateRadar — Détection de discours de haine

Application Streamlit qui analyse un texte (ou un fichier) et estime s’il contient du discours de haine.

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Ouvre ensuite [http://localhost:8501](http://localhost:8501).

## Réentraîner le modèle

```bash
python train_model.py
```

Cela régénère `modele_haine.pkl`, `vectorizer.pkl` et `threshold.pkl`.

## Docker

```bash
docker build -t hateradar .
docker run -p 8501:8501 hateradar
```

## Fonctionnalités

- Analyse de texte (modèle TF-IDF + régression logistique)
- Upload de fichiers (TXT, CSV, PDF, images avec OCR optionnel)
- Formulaire de signalement (webhook n8n)
