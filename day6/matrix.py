import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from xgboost import XGBClassifier
import optuna
import os
# The following block is commented out because 'customers.csv' does not have a 'target' or 'city' column.
# The actual classifier code below uses the breast cancer dataset which contains the 'target' column.
#
# file_name = "customers.csv"
# if os.path.exists(file_name):
#   print(f"{file_name} exist")
# else:
#   print(f"{file_name} not exist")
# 
# df = pd.read_csv("customers.csv")
# df.head()
# 
# 
# X = df.drop("target",axis=1)
# y = df["target"]
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# 
# from sklearn.preprocessing import OneHotEncoder
# one = OneHotEncoder()
# 
# # The error indicates that the 'city' column does not exist in the DataFrame 'df'.
# # The available columns in 'df' are:
# print("Available columns in df:", df.columns.tolist())
# 
# important = pd.Series(
#     rf.feature_importances_,
#     index=X.columns
# )
# 
# important = important.sort_values(
#     ascending=False
# ).head(10).plot.barh()
# 
# from sklearn.preprocessing import LabelEncoder
# encoder = LabelEncoder()
# for col in df.columns:
#   if df[col].dtype == "object":
#     df[col] = encoder.fit_transform(df[col])


import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

# Ensure the breast cancer dataset is loaded and split
data = load_breast_cancer(as_frame=True)
df = data.frame
X = df.drop("target",axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest Classifier and make predictions
rf = RandomForestClassifier()
rf.fit(X_train,y_train)
rf_pred = rf.predict(X_test)

# Calculate metrics
precision = precision_score(y_test,rf_pred)
recall = recall_score(y_test,rf_pred)
f1 = f1_score(y_test,rf_pred)


import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
cm = confusion_matrix(
    y_test,
    rf_pred
)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=rf.classes_
)
disp.plot(cmap="Grays_r")
plt.title("confusion matrix")
plt.show()


from sklearn.metrics import roc_auc_score

y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
roc_score = roc_auc_score(y_test, y_prob)
print("ROC AUC :",roc_score)

from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

fpr, tpr, thresholds = roc_curve(
    y_test, 
    y_prob
)
plt.figure(figsize=(8, 6))
plt.plot(
    fpr, 
    tpr, 
    label = f"ROC Curve (AUC = {roc_score:.2f})"
)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
# Baseline Model
model = XGBClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Baseline Accuracy:",accuracy_score(y_test,y_pred))

# Grid search

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 4, 5],
    'learning_rate': [0.01, 0.1, 0.2]
}
grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='accuracy',
    cv=5
)

grid.fit(X_train, y_train)
best_params = grid.best_params_
print("Best Parameters:", best_params)
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
print("Grid Search Accuracy:",accuracy_score(y_test,y_pred))

from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Random Search(simple)

random_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 4, 5],
    'learning_rate': [0.01, 0.1, 0.2]
}

random_search = RandomizedSearchCV(
    estimator=XGBClassifier(random_state=42),
    param_distributions=random_params,
    scoring='accuracy',
    cv=3,
    n_iter=10,
    random_state=42
)
random_search.fit(X_train,y_train)
print("Best Parameters:",random_search.best_params_)
best_random = random_search.best_estimator_
prediction = best_random.predict(X_test)
print("Random Search Accuracy:",accuracy_score(y_test,prediction))

import optuna
def objective(trail):
  print("OUP PUT")

  model = XGBClassifier(
      n_estimators = trail.suggest_int("n_estimators",100,500),
      max_depth = trail.suggest_int("max_depth",3,10),
      learning_rate = trail.suggest_float("learning_rate",0.01,0.3),
      random_state=42
  )
  model.fit(X_train,y_train)
  y_pred = model.predict(X_test)
  return accuracy_score(y_test,y_pred)


study = optuna.create_study(direction="maximize")
study.optimize(objective,n_trials=10)
best_params = study.best_params
print("Best Parameters:",best_params)
best_model = XGBClassifier(
    **study.best_params,
    random_state=42
)
best_model.fit(X_train,y_train)
y_pred = best_model.predict(X_test)
print("Optuna Accuracy:",accuracy_score(y_test,y_pred))

from imblearn.over_sampling import RandomOverSampler
ros=RandomOverSampler(random_state=42)
x_sampled,y_sampled=ros.fit_resample(X_train,y_train)

from imblearn.under_sampling import RandomUnderSampler
rus = RandomUnderSampler(random_state=42)
x_sampled,y_sampled = rus.fit_resample(X_train,y_train)

from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
x_sampled,y_sampled = smote.fit_resample(X_train,y_train)

print(y_sampled.value_counts())

from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier(class_weight="balanced")
model.fit(X_train,y_train)

#xgb

ratio = len(y_train[y_train==0])/len(y_train[y_train==1])
model = XGBClassifier(scale_pos_weight=ratio)
model.fit(X_train,y_train)

prob = model.predict_proba(X_test)[:,1]
thresholds = 0.40
predictions = (prob>=thresholds).astype(int)

for thresholds in[0.5,0.4,0.2]:
  predictions = (prob>=thresholds).astype(int)
  print(precision_score(y_test,predictions))

#summary plot
import shap
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(
    shap_values,
    X_test,
    feature_names=X_test.columns,
)

#Forceplot
shap.initjs()
shap.force_plot(
    explainer.expected_value,
    shap_values[0],
    X_test.iloc[0],
    feature_names=X_test.columns
)