# =======================
# 1. Import Libraries
# =======================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# =======================
# 2. Load Dataset
# =======================
# Use your own data.csv file (spam/ham dataset)
df = pd.read_csv("data.csv")   # <= keep file in same folder

# =======================
# 3. Preprocessing
# =======================
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['message']
y = df['label']

# =======================
# 4. Train-Test Split
# =======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# =======================
# 5. TF-IDF Vectorization
# =======================
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# =======================
# 6. Train Model
# =======================
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# =======================
# 7. Predictions
# =======================
y_pred = model.predict(X_test_tfidf)

# =======================
# 8. Evaluation
# =======================
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =======================
# 9. Custom Input Prediction
# =======================
def predict_email(text):
    text_tfidf = vectorizer.transform([text])
    pred = model.predict(text_tfidf)[0]
    return "Spam" if pred == 1 else "Ham"

# Examples
print("\nTest Email 1:", predict_email("Congratulations! You won a cash prize"))
print("Test Email 2:", predict_email("Please send me the assignment file"))
