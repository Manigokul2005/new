# Step 1: Import libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# Step 2: Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("Dataset shape:", df.shape)
print(df.head())

# Step 3: Exploratory Data Analysis (EDA)
sns.pairplot(df, hue="target", diag_kind="kde")
plt.show()

# Step 4: Split data
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 5: Build pipelines for different models
pipelines = {
    'log_reg': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=200))
    ]),
    'rf': Pipeline([
        ('clf', RandomForestClassifier())
    ]),
    'svm': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC())
    ])
}

# Step 6: Train and evaluate models
for name, pipeline in pipelines.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    print(f"\nModel: {name}")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

# Step 7: Hyperparameter tuning (example with RandomForest)
param_grid = {
    'clf__n_estimators': [50, 100, 200],
    'clf__max_depth': [None, 5, 10]
}
grid = GridSearchCV(pipelines['rf'], param_grid, cv=3)
grid.fit(X_train, y_train)
print("\nBest RandomForest params:", grid.best_params_)

# Step 8: Save best model
best_model = grid.best_estimator_
joblib.dump(best_model, "best_model.pkl")
print("Best model saved as best_model.pkl")

# Step 9: Load and predict with saved model
loaded_model = joblib.load("best_model.pkl")
sample = [[5.1, 3.5, 1.4, 0.2]]
print("Prediction for sample:", loaded_model.predict(sample))
