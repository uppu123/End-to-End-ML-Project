import os
import pandas as pd
import numpy as np
import sys
import dill
from src.exception import CustomException
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

def save_object(file_path, obj):         ### to save a object in a file using dill library as pickle library is not able to save the object of our class
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)
    

def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    try:
        report = {}
        for i in range(len(models)):
            model = list(models.values())[i]
            para = param[list(models.keys())[i]]

            gs = GridSearchCV(model, para, cv=3)
            gs.fit(X_train, y_train)  # Fit the model and get the best parameters


            model.set_params(**gs.best_params_)  # Set the best parameters to the model
            model.fit(X_train, y_train)  # Train model
            y_test_pred = model.predict(X_test)  # Predict on test data

            test_model_score = r2_score(y_test, y_test_pred)  # Evaluate model using R2 score
            report[list(models.keys())[i]] = test_model_score  # Store the score in the report dictionary

        return report

    except Exception as e:
        raise CustomException(e, sys)
    

# def evaluate_models(X_train, y_train, X_test, y_test, models, param):
#     try:
#         report = {}
#         best_models = {}

#         for key in models:
#             model = models[key]
#             para = param[key]

#             gs = GridSearchCV(model, para, cv=3)
#             gs.fit(X_train, y_train)

#             best_model = gs.best_estimator_

#             y_pred = best_model.predict(X_test)

#             score = r2_score(y_test, y_pred)

#             report[key] = score
#             best_models[key] = best_model

#         return report, best_models
    
#     except Exception as e:
#         raise CustomException(e, sys)


def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise CustomException(e, sys)