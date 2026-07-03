import json
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import NotFittedError


class IntentClassifier:

    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "models", "intent_model.pkl")
        vectorizer_path = os.path.join(base_dir, "models", "vectorizer.pkl")

        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)

            with open(vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
        else:
            self.vectorizer = TfidfVectorizer()
            self.model = LogisticRegression()

    def load_data(self, filepath):
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)

        texts = []
        labels = []

        for intent in data["intents"]:
            tag = intent["intent"]
            examples = intent["text"]

            for sentence in examples:
                texts.append(sentence)
                labels.append(tag)

        return texts, labels

    def train(self, filepath):
        texts, labels = self.load_data(filepath)

        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_dir = os.path.join(base_dir, "models")
        os.makedirs(model_dir, exist_ok=True)

        with open(os.path.join(model_dir, "intent_model.pkl"), "wb") as f:
            pickle.dump(self.model, f)

        with open(os.path.join(model_dir, "vectorizer.pkl"), "wb") as f:
            pickle.dump(self.vectorizer, f)

    def predict(self, text):
        try:
            X = self.vectorizer.transform([text])
            return self.model.predict(X)[0]
        except NotFittedError:
            return "UNKNOWN"
