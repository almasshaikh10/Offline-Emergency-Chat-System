"""Emergency Message ML Classifier"""

import csv
import json
import math
import re
import os
import pickle
from collections import defaultdict, Counter

class TFIDFVectorizer:
    def __init__(self, max_features=500):
        self.max_features = max_features
        self.vocab = {}
        self.idf_scores = {}
        self.fitted = False

    def _tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        tokens = text.split()
        return [t for t in tokens if len(t) > 1]

    def fit(self, texts):
        doc_count = len(texts)
        doc_freq = defaultdict(int)
        all_words = Counter()

        for text in texts:
            tokens = set(self._tokenize(text))
            for token in tokens:
                doc_freq[token] += 1
            for token in self._tokenize(text):
                all_words[token] += 1

        top_words = [w for w, _ in all_words.most_common(self.max_features)]
        self.vocab = {w: i for i, w in enumerate(top_words)}

        for word, idx in self.vocab.items():
            df = doc_freq.get(word, 0)
            self.idf_scores[idx] = math.log((doc_count + 1) / (df + 1)) + 1

        self.fitted = True
        return self

    def transform(self, texts):
        vectors = []
        for text in texts:
            tokens = self._tokenize(text)
            tf = Counter(tokens)
            total = len(tokens) or 1
            vec = [0.0] * len(self.vocab)
            for token, count in tf.items():
                if token in self.vocab:
                    idx = self.vocab[token]
                    tfidf = (count / total) * self.idf_scores.get(idx, 1)
                    vec[idx] = tfidf
            vectors.append(vec)
        return vectors

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)


class NaiveBayesClassifier:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.classes = []
        self.class_priors = {}
        self.feature_probs = {}
        self.n_features = 0

    def fit(self, X, y):
        self.classes = list(set(y))
        n_samples = len(y)
        self.n_features = len(X[0]) if X else 0

        class_counts = Counter(y)

        for cls in self.classes:
            self.class_priors[cls] = math.log(class_counts[cls] / n_samples)
            cls_vectors = [X[i] for i in range(len(y)) if y[i] == cls]

            feature_sums = [sum(v[j] for v in cls_vectors) for j in range(self.n_features)]
            total = sum(feature_sums) + self.alpha * self.n_features

            self.feature_probs[cls] = [
                math.log((s + self.alpha) / total)
                for s in feature_sums
            ]

        return self

    def predict(self, X):
        predictions = []
        for vec in X:
            scores = {}
            for cls in self.classes:
                score = self.class_priors[cls]
                for j, val in enumerate(vec):
                    if val > 0:
                        score += val * self.feature_probs[cls][j]
                scores[cls] = score
            predictions.append(max(scores, key=scores.get))
        return predictions

    def predict_proba(self, X):
        results = []
        for vec in X:
            scores = {}
            for cls in self.classes:
                score = self.class_priors[cls]
                for j, val in enumerate(vec):
                    if val > 0:
                        score += val * self.feature_probs[cls][j]
                scores[cls] = score

            max_score = max(scores.values())
            exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
            total = sum(exp_scores.values())
            probs = {k: v / total for k, v in exp_scores.items()}
            results.append(probs)
        return results


class EmergencyClassifier:

    # Default UI labels for your app
    PRIORITY_MAP = {
        'emergency': ('🆘 EMERGENCY', 'critical', '#FF0000'),
        'error_report': ('⚠️ ERROR REPORT', 'high', '#FFA500'),
        'instruction': ('📘 INSTRUCTION', 'medium', '#00BFFF'),
        'general_chat': ('💬 GENERAL CHAT', 'low', '#00FF7F'),
        'gratitude': ('🙏 GRATITUDE', 'low', '#32CD32'),

        # fallback for old categories
        'GENERAL': ('💬 GENERAL', 'low', '#00FF7F'),
    }

    def __init__(self):
        self.vectorizer = TFIDFVectorizer(max_features=500)
        self.classifier = NaiveBayesClassifier(alpha=0.5)
        self.trained = False
        self.accuracy = 0.0

    # FIXED: Works with your dataset (message,intent)
    def load_dataset(self, filepath):
        texts, labels = [], []

        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)

            print(f"📄 Dataset Columns Found: {reader.fieldnames}")

            if "message" not in reader.fieldnames:
                raise KeyError("Dataset must contain column: 'message'")
            if "intent" not in reader.fieldnames:
                raise KeyError("Dataset must contain column: 'intent'")

            for row in reader:
                texts.append(row["message"])
                labels.append(row["intent"])

        return texts, labels

    def train(self, filepath):
        print("📊 Loading dataset...")
        texts, labels = self.load_dataset(filepath)
        print(f"   Loaded {len(texts)} samples")

        print("🔧 Training TF-IDF...")
        X = self.vectorizer.fit_transform(texts)

        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = labels[:split], labels[split:]

        print("🤖 Training classifier...")
        self.classifier.fit(X_train, y_train)

        preds = self.classifier.predict(X_test)
        correct = sum(1 for p, t in zip(preds, y_test) if p == t)
        self.accuracy = correct / len(y_test) if y_test else 0

        print(f"✅ Training complete! Accuracy: {self.accuracy:.1%}")

        self.trained = True
        return self.accuracy

    def classify(self, message):
        if not self.trained:
            return {
                "category": "general_chat",
                "label": "💬 GENERAL CHAT",
                "priority": "low",
                "color": "#00FF7F",
                "confidence": 0,
                "all_probs": {}
            }

        vec = self.vectorizer.transform([message])
        category = self.classifier.predict(vec)[0]
        proba = self.classifier.predict_proba(vec)[0]

        confidence = proba.get(category, 0)

        info = self.PRIORITY_MAP.get(category, self.PRIORITY_MAP["GENERAL"])

        return {
            "category": category,
            "label": info[0],
            "priority": info[1],
            "color": info[2],
            "confidence": round(confidence * 100, 1),
            "all_probs": {k: round(v * 100, 1) for k, v in proba.items()}
        }

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"💾 Model saved to {path}")

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)


if __name__ == '__main__':
    clf = EmergencyClassifier()

    dataset_path = r"C:\Users\HASAN\Favorites\Downloads\files\data\dataset_500_messages.csv"

    clf.train(dataset_path)

    model_path = os.path.join(os.path.dirname(__file__), 'emergency_model.pkl')
    clf.save(model_path)

    print("\n🧪 Test Predictions:")
    tests = [
        "help something went wrong in the system",
        "thanks bro appreciate it",
        "i need instructions for setup",
        "hello are you there?",
        "this is an emergency situation"
    ]

    for t in tests:
        result = clf.classify(t)
        print(f"   [{result['priority'].upper()}] \"{t}\"")
        print(f"   → {result['label']} ({result['confidence']}% confidence)")

