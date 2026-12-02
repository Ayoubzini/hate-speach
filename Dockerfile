# Utilise une version légère de Python
FROM python:3.9-slim

# Dossier de travail
WORKDIR /app

# Copie et installation des bibliothèques
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie tout le dossier dans Docker
COPY . .

# Port pour Streamlit
EXPOSE 8501

# Lancement de l'app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]