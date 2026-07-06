# Первый образец класса 0 из sklearn load_wine — присылаем исходные имена колонок.
SAMPLE = {
    "alcohol": 14.23,
    "malic_acid": 1.71,
    "ash": 2.43,
    "alcalinity_of_ash": 15.6,
    "magnesium": 127.0,
    "total_phenols": 2.8,
    "flavanoids": 3.06,
    "nonflavanoid_phenols": 0.28,
    "proanthocyanins": 2.29,
    "color_intensity": 5.64,
    "hue": 1.04,
    "od280/od315_of_diluted_wines": 3.92,
    "proline": 1065.0,
}


def test_predict_happy_path(client):
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200

    body = response.json()
    assert body["predicted_class"] in {"class_0", "class_1", "class_2"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6


def test_predict_missing_feature_returns_422(client):
    response = client.post("/predict", json={"alcohol": 14.23})
    assert response.status_code == 422
