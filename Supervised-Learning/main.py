import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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

x = df[['studytime', 'failures','freetime']]
y= df['result']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=df["result"])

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