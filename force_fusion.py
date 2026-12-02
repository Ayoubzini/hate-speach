import pandas as pd

# 1. Charger tes 4671 messages de haine
df_haine = pd.read_csv("clean_labeled_data.csv")
# On s'assure de ne garder que la haine actuelle pour l'instant
df_haine = df_haine[df_haine['label'] == 1] 

# 2. Charger le gros fichier Kaggle
file_name = "training.1600000.processed.noemoticon.csv"
print(f"Lecture de {file_name}...")

try:
    # On lit le fichier Kaggle (les messages positifs sont le code 4)
    df_kaggle = pd.read_csv(file_name, encoding='latin-1', header=None)
    df_kaggle.columns = ['target', 'id', 'date', 'flag', 'user', 'text']
    
    # Extraire 10 000 messages positifs
    df_gentil = df_kaggle[df_kaggle['target'] == 4].sample(n=10000, random_state=42)
    df_gentil = df_gentil[['text']]
    df_gentil.columns = ['text']
    df_gentil['label'] = 0
    
    print(f"Extraction réussie : {len(df_gentil)} messages sains récupérés.")

    # 3. Fusionner
    df_final = pd.concat([df_haine, df_gentil], ignore_index=True)
    
    # 4. Sauvegarder
    df_final.to_csv("clean_labeled_data.csv", index=False)
    print("Fichier clean_labeled_data.csv mis à jour avec 10 000 messages sains !")
    print(f"Nouvelle répartition :\n{df_final['label'].value_counts()}")

except Exception as e:
    print(f"ERREUR : {e}")