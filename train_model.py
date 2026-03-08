
import pandas as pd
import re
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("Loading dataset...")
df = pd.read_csv("dataset/sentiment_dataset.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]','',text)
    return text

df["text"] = df["text"].apply(clean_text)

X = df["text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", MultinomialNB())
])

params = {
    "tfidf__ngram_range":[(1,1),(1,2)],
    "model__alpha":[0.1,0.5,1]
}

grid = GridSearchCV(pipeline, params, cv=3)
grid.fit(X_train, y_train)

pred = grid.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))

# Save model
pickle.dump(grid, open("model.pkl","wb"))

print("Model saved as model.pkl")
