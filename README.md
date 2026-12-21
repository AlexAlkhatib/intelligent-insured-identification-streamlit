# 🫆 Intelligent Insured Identification

Application Streamlit qui estime, avec une régression logistique, si un assuré est identifié ou non à partir de son dossier.

## Dépendances

Voir `requirements.txt` : streamlit, pandas, numpy, matplotlib, seaborn, scipy, scikit-learn (1.10 ou plus), joblib.

## Lancer l'application

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Application en ligne : https://intelligent-insured-identification.streamlit.app

## Déploiement (Streamlit Community Cloud)

1. Colle le contenu de `streamlit_app.py` dans le fichier `streamlit_app.py` du dépôt GitHub.
2. Colle le contenu de `requirements.txt` dans le fichier `requirements.txt` du dépôt GitHub.
3. Le fichier `old/data/dataset.csv` doit rester présent sur la branche `main` du dépôt `intelligent-insured-identification`.
