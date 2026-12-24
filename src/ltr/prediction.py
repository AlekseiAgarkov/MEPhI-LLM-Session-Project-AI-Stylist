import json

import lightgbm as lgb


class LTRPredictor:
    def __init__(self, model_path, best_iter_path):
        self.model = lgb.Booster(model_file=str(model_path))
        with open(best_iter_path) as f:
            self.best_iter = json.load(f)['best_iteration']

    def predict(self, X, num_iteration=None):
        if num_iteration is None:
            num_iteration = self.best_iter
        return self.model.predict(X, num_iteration=num_iteration)
