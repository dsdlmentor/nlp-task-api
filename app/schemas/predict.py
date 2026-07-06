from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Признаки образца вина (13 химических характеристик).

    Поле ``od280/od315_of_diluted_wines`` содержит слэш и не может быть именем
    Python-атрибута, поэтому хранится под alias — запрос присылает исходное имя
    колонки, ровно как ждёт модель.
    """

    model_config = ConfigDict(populate_by_name=True)

    alcohol: float
    malic_acid: float
    ash: float
    alcalinity_of_ash: float
    magnesium: float
    total_phenols: float
    flavanoids: float
    nonflavanoid_phenols: float
    proanthocyanins: float
    color_intensity: float
    hue: float
    od280_od315_of_diluted_wines: float = Field(..., alias="od280/od315_of_diluted_wines")
    proline: float


class PredictResponse(BaseModel):
    """Предсказанный класс вина и вероятности по всем классам."""

    predicted_class: str
    probabilities: dict[str, float]
