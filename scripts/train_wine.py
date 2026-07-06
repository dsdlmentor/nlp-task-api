"""Обучает игрушечный классификатор вина и кладёт его в models/wine_model.pkl.

Это заглушка табличной модели из прошлого проекта: sklearn-датасет `load_wine`,
RandomForest, порядок признаков совпадает с FEATURE_ORDER в app/main.py. Файл
нужен и локально, и в CI (тесты /predict), и в Docker-образе.
"""

from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier

X, y = load_wine(return_X_y=True, as_frame=True)
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X, y)

Path("models").mkdir(exist_ok=True)
joblib.dump(clf, "models/wine_model.pkl")
print(f"saved models/wine_model.pkl (features: {list(X.columns)})")
