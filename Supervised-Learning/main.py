import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------CLASSIFICATION PROBLEM---------

df = pd.read_csv('Dataset/student_data.csv')

# print(df);
# print(df.shape);
# print(df.info());
# print(df.describe());

df['result'] = df['G3'].apply(lambda x: 'pass' if x >= 10 else 'fail')
df['activities'] = df['activities'].map({
    'yes': 1,
    'no': 0
})

x = df[['failures','freetime', 'Walc','age','activities']]
y= df['result']

# TEST TRAIN SPLIT
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# BASE LINE ACCURACY
baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(x_train, y_train)
baseline_predictions = baseline.predict(x_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

print("Baseline accuracy:", baseline_accuracy * 100)

# print("Training features:", x_train.shape)
# print("Testing features:", x_test.shape)
# print("Training labels:", y_train.shape)
# print("Testing labels:", y_test.shape)
# print(x.dtypes)

model = DecisionTreeClassifier(random_state=42,max_depth=3)
model.fit(x_train, y_train)

Featureimportance = pd.DataFrame({
    'feature': x.columns,
    'importance': model.feature_importances_
})
print(Featureimportance.sort_values(
    by='importance',
    ascending=False
))

print("Training accuracy:", model.score(x_train, y_train) * 100)
print("training completed")

y_prediction = model.predict(x_test)

test_accuracy = accuracy_score(y_test, y_prediction)
print("Testing accuracy:", test_accuracy )

print("Classification Report:\n", classification_report(y_test, y_prediction))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_prediction))

# CROSS VALIDATION
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
scores = cross_val_score(model, x_train, y_train, cv=cv, scoring='accuracy')

print("Cross-validation scores:", scores)
print("Mean cross-validation score:", scores.mean() * 100)

# HYPERPARAMETER TUNING
param_grid = {
    'max_depth': [2, 3, 4, 5, 6],
    'min_samples_split': [2, 3, 10],
    'min_samples_leaf': [1, 2, 4],
    'class_weight': [None, 'balanced'],
}

grid_search = GridSearchCV(estimator=DecisionTreeClassifier(random_state=42), param_grid=param_grid, cv=cv, scoring='f1_macro', n_jobs=-1)
grid_search.fit(x_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best CV F1 score:", grid_search.best_score_)

# ---------REGRESSION PROBLEM---------