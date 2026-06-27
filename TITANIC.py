
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
df = pd.read_csv("train.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())


df["Age"].fillna(df["Age"].median(), inplace=True)

df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)


df.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"], inplace=True)

# Convert Sex (male/female) to numbers (0/1)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# Convert Embarked to numbers
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

print(df.isnull().sum())  # should be all zeros now
print(df.head())
# Survival count
sns.countplot(x="Survived", data=df)
plt.title("Survival Count (0 = No, 1 = Yes)")
plt.savefig("survival_count.png")
plt.show()

# Survival by gender
sns.countplot(x="Survived", hue="Sex", data=df)
plt.title("Survival by Gender (0=Male, 1=Female)")
plt.savefig("survival_by_gender.png")
plt.show()

# Age distribution
sns.histplot(df["Age"], kde=True)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

# Make predictions# Separate features (X) from the target (y)
X = df.drop("Survived", axis=1)
y = df["Survived"]

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Build a Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model trained!")
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Detailed report
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()

importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.savefig("feature_importance.png")
plt.show()
