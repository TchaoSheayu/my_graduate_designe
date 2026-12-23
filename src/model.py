from sklearn.ensemble import GradientBoostingRegressor

from src.baseline import people
from src.features import model_inputs


def predict_day(train, day, scheme, params):
    """每次重新拟合，目标日只取白名单中的特征。"""
    if train.empty or train.date.max() >= day.date.min():
        raise ValueError("训练截止日期必须早于目标日")
    model = GradientBoostingRegressor(**params)
    model.fit(model_inputs(train, scheme), train.passenger_count)
    return people(day, model.predict(model_inputs(day, scheme)))
