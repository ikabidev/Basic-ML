import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv('Dataset/student_data.csv')

# print(df);
# print(df.shape);
# print(df.info());
# print(df.describe());

df['result'] = df['G3'].apply(lambda x: 'pass' if x >= 10 else 'fail')

df['internet'] = df['internet'].map({
    'yes': 1,
    'no': 0
})

x = df[['studytime', 'failures', 'absences','internet']]
y= df['result']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=df["result"])

# print("Training features:", x_train.shape)
# print("Testing features:", x_test.shape)

# print("Training labels:", y_train.shape)
# print("Testing labels:", y_test.shape)

# print(x.dtypes)

model = DecisionTreeClassifier(random_state=42,max_depth=3, class_weight='balanced')
model.fit(x_train, y_train)

# print("Training accuracy:", model.score(x_train, y_train) * 100)
print("training completed")

y_prediction = model.predict(x_test)

test_accuracy = accuracy_score(y_test, y_prediction)
print("Testing accuracy:", test_accuracy )

print("Classification Report:\n", classification_report(y_test, y_prediction))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_prediction))