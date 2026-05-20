# Predictive Modeling Using Machine Learning
# Student Pass/Fail Prediction Project

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# -----------------------------
# STEP 1: Create Dataset
# -----------------------------

data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 2, 5, 6, 1, 7, 8, 3],
    'Attendance': [50, 60, 65, 70, 75, 80, 85, 90, 55, 78, 82, 45, 88, 95, 67],
    'Sleep_Hours': [4, 5, 6, 6, 7, 7, 8, 8, 5, 7, 6, 4, 8, 9, 6],
    'Pass': [0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

# Save dataset as CSV file
df.to_csv("student_data.csv", index=False)

print("Dataset Created Successfully!")
print(df)

# -----------------------------
# STEP 2: Define Features & Target
# -----------------------------

X = df[['Hours_Studied', 'Attendance', 'Sleep_Hours']]
y = df['Pass']

# -----------------------------
# STEP 3: Split Dataset
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -----------------------------
# STEP 4: Train Model
# -----------------------------

model = DecisionTreeClassifier()

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# -----------------------------
# STEP 5: Predict Results
# -----------------------------

y_pred = model.predict(X_test)

print("\nPredicted Values:")
print(y_pred)

# -----------------------------
# STEP 6: Accuracy
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy of Model:")
print(accuracy * 100)

# -----------------------------
# STEP 7: Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

plt.show()

# -----------------------------
# STEP 8: Visualization Graph
# -----------------------------

plt.figure(figsize=(8,5))

plt.plot(df['Hours_Studied'], label='Hours Studied')
plt.plot(df['Attendance'], label='Attendance')
plt.plot(df['Sleep_Hours'], label='Sleep Hours')

plt.title("Student Performance Analysis")

plt.xlabel("Students")

plt.ylabel("Values")

plt.legend()

plt.savefig("student_performance_graph.png")

plt.close()

# -----------------------------
# STEP 9: Custom Prediction
# -----------------------------

new_data = pd.DataFrame([[6, 85, 7]],
columns=['Hours_Studied', 'Attendance', 'Sleep_Hours'])

prediction = model.predict(new_data)

print("\nCustom Prediction Result:")

if prediction[0] == 1:
    print("Student Will PASS")
else:
    print("Student Will FAIL")