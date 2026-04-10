"""
K-Means Clustering for Emergency Message Analysis
==================================================
Unsupervised ML module that discovers natural groupings in message data
WITHOUT using predefined labels — pure pattern discovery.

Compatible with: dataset_500_messages.csv (same data used by train_model.py)
Produces:        cluster_results.json  (saved in data/ folder)

How it connects to the project:
  - Uses the same TFIDFVectorizer from train_model.py to vectorize messages
  - Groups messages into K clusters based on word pattern similarity
  - Compares discovered clusters vs. known intents (emergency, gratitude, etc.)
  - Results can be loaded by server.py / dashboard.py for extra analytics
"""

import csv
import json
import math
import random
import os
import pickle
from collections import defaultdict, Counter

# ─── Reuse the TF-IDF vectorizer already in this project ─────────────────────
from train_model import TFIDFVectorizer


# ─── Pure-Python K-Means (no sklearn / numpy required) ───────────────────────

class KMeansClustering:
    """
    K-Means Clustering — Unsupervised Machine Learning

    Algorithm:
      1. Randomly initialise K centroids (K-Means++ strategy for stability)
      2. Assign every data point to its nearest centroid (Euclidean distance)
      3. Recompute each centroid as the mean of its assigned points
      4. Repeat 2-3 until assignments stop changing or max_iter is reached

    Parameters
    ----------
    k          : number of clusters to find
    max_iter   : maximum iterations before stopping
    tol        : convergence tolerance (min centroid shift to continue)
    random_seed: reproducibility seed
    """

    def __init__(self, k=5, max_iter=100, tol=1e-4, random_seed=42):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.random_seed = random_seed
        self.centroids = []       # list of k centroid vectors
        self.labels_ = []         # cluster assignment per data point
        self.inertia_ = 0.0       # sum of squared distances to centroids
        self.n_iter_ = 0          # actual iterations run

    # ── Maths helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _euclidean(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    @staticmethod
    def _mean_vector(vectors):
        n = len(vectors)
        dim = len(vectors[0])
        return [sum(v[d] for v in vectors) / n for d in range(dim)]

    # ── K-Means++ initialisation (smarter than pure random) ──────────────────

    def _init_centroids_plusplus(self, X):
        random.seed(self.random_seed)
        centroids = [random.choice(X)]                   # 1st centroid: random

        for _ in range(1, self.k):
            # Squared distance from each point to its nearest existing centroid
            dists = []
            for x in X:
                d = min(self._euclidean(x, c) ** 2 for c in centroids)
                dists.append(d)

            total = sum(dists)
            if total == 0:
                centroids.append(random.choice(X))
                continue

            # Weighted random selection — points farther away are more likely
            probs = [d / total for d in dists]
            cumulative = []
            acc = 0.0
            for p in probs:
                acc += p
                cumulative.append(acc)

            r = random.random()
            for idx, cp in enumerate(cumulative):
                if r <= cp:
                    centroids.append(X[idx])
                    break
            else:
                centroids.append(X[-1])

        return centroids

    # ── Core fit ──────────────────────────────────────────────────────────────

    def fit(self, X):
        """Fit K-Means on a list of equal-length float vectors."""
        if len(X) < self.k:
            raise ValueError(f"Need at least {self.k} samples, got {len(X)}")

        self.centroids = self._init_centroids_plusplus(X)

        for iteration in range(self.max_iter):
            # Step 1 — assign each point to nearest centroid
            assignments = [
                min(range(self.k),
                    key=lambda ci, x=x: self._euclidean(x, self.centroids[ci]))
                for x in X
            ]

            # Step 2 — recompute centroids
            new_centroids = []
            for ci in range(self.k):
                members = [X[i] for i, a in enumerate(assignments) if a == ci]
                if members:
                    new_centroids.append(self._mean_vector(members))
                else:
                    new_centroids.append(self.centroids[ci])   # empty cluster: keep old

            # Step 3 — check convergence
            shift = max(
                self._euclidean(old, new)
                for old, new in zip(self.centroids, new_centroids)
            )
            self.centroids = new_centroids
            self.n_iter_ = iteration + 1

            if shift < self.tol:
                print(f"   ✅ Converged after {self.n_iter_} iterations (shift={shift:.6f})")
                break
        else:
            print(f"   ⚠️  Reached max iterations ({self.max_iter})")

        self.labels_ = assignments

        # Inertia = total within-cluster sum of squared distances
        self.inertia_ = sum(
            self._euclidean(X[i], self.centroids[a]) ** 2
            for i, a in enumerate(assignments)
        )
        return self

    def predict(self, X):
        """Assign new vectors to nearest centroid."""
        return [
            min(range(self.k),
                key=lambda ci, x=x: self._euclidean(x, self.centroids[ci]))
            for x in X
        ]


# ─── Elbow Method — find optimal K ───────────────────────────────────────────

def find_optimal_k(X, k_range=range(2, 9)):
    """
    Run K-Means for multiple values of K and record inertia.
    The 'elbow' (biggest drop in inertia) suggests the best K.
    """
    results = []
    print("\n📐 Elbow Method — testing K values:")
    for k in k_range:
        km = KMeansClustering(k=k, max_iter=50, random_seed=42)
        km.fit(X)
        results.append({"k": k, "inertia": round(km.inertia_, 4)})
        print(f"   K={k}  inertia={km.inertia_:.4f}  ({km.n_iter_} iters)")
    return results


# ─── Main analysis pipeline ───────────────────────────────────────────────────

def run_clustering(dataset_path, k=5, output_dir=None):
    """
    Full pipeline:
      load CSV → vectorize messages → cluster → report → save JSON
    """
    print("=" * 60)
    print("🔵 K-MEANS CLUSTERING — Emergency Message Analysis")
    print("=" * 60)

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    print(f"\n📂 Loading: {dataset_path}")
    messages, true_labels = [], []
    with open(dataset_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            messages.append(row["message"])
            true_labels.append(row["intent"])

    print(f"   Loaded {len(messages)} messages")
    print(f"   Known intents: {sorted(set(true_labels))}")

    # ── 2. Vectorize (reuse project's TF-IDF) ────────────────────────────────
    print("\n🔧 Vectorizing with TF-IDF (reusing train_model.TFIDFVectorizer)...")
    vec = TFIDFVectorizer(max_features=200)
    X = vec.fit_transform(messages)
    print(f"   Feature matrix: {len(X)} × {len(X[0])}")

    # ── 3. Elbow method ───────────────────────────────────────────────────────
    elbow_results = find_optimal_k(X, k_range=range(2, 9))

    # ── 4. Fit final model ────────────────────────────────────────────────────
    print(f"\n🤖 Fitting K-Means with K={k}...")
    km = KMeansClustering(k=k, max_iter=150, random_seed=42)
    km.fit(X)
    print(f"   Final inertia: {km.inertia_:.4f}")

    # ── 5. Analyse clusters ───────────────────────────────────────────────────
    print(f"\n📊 Cluster Analysis:")
    clusters = defaultdict(list)
    for i, label in enumerate(km.labels_):
        clusters[label].append(i)

    cluster_reports = []
    for ci in range(k):
        indices = clusters[ci]
        cluster_messages   = [messages[i]    for i in indices]
        cluster_true_labels = [true_labels[i] for i in indices]

        # Dominant intent inside this cluster
        intent_counts  = Counter(cluster_true_labels)
        dominant_intent = intent_counts.most_common(1)[0][0]
        purity = intent_counts.most_common(1)[0][1] / len(indices) if indices else 0

        # Top words (most frequent tokens in cluster)
        all_words = []
        for msg in cluster_messages:
            all_words.extend(msg.lower().split())
        top_words = [w for w, _ in Counter(all_words).most_common(5)]

        print(f"\n  Cluster {ci}  ({len(indices)} messages)")
        print(f"    Dominant intent : {dominant_intent}  ({purity:.0%} purity)")
        print(f"    Top words       : {', '.join(top_words)}")
        print(f"    Intent breakdown: {dict(intent_counts.most_common())}")
        print(f"    Sample messages :")
        for msg in cluster_messages[:3]:
            print(f"      - \"{msg}\"")

        cluster_reports.append({
            "cluster_id":       ci,
            "size":             len(indices),
            "dominant_intent":  dominant_intent,
            "purity":           round(purity, 4),
            "top_words":        top_words,
            "intent_breakdown": dict(intent_counts),
            "sample_messages":  cluster_messages[:5],
        })

    # ── 6. Overall purity score ───────────────────────────────────────────────
    correct = sum(
        Counter(true_labels[i] for i in clusters[ci]).most_common(1)[0][1]
        for ci in range(k)
        if clusters[ci]
    )
    overall_purity = correct / len(messages)
    print(f"\n🎯 Overall Clustering Purity: {overall_purity:.2%}")
    print("   (How well unsupervised clusters align with true intents)")

    # ── 7. Save results ───────────────────────────────────────────────────────
    output_dir = output_dir or os.path.dirname(dataset_path)
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "cluster_results.json")

    output = {
        "k":              k,
        "total_messages": len(messages),
        "inertia":        round(km.inertia_, 4),
        "overall_purity": round(overall_purity, 4),
        "elbow_data":     elbow_results,
        "clusters":       cluster_reports,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 Results saved → {out_path}")
    print("=" * 60)
    return output, km, vec


# ─── Classify a single new message ───────────────────────────────────────────

def classify_new_message(message, km_model, vectorizer):
    """
    Assign a new message to a cluster on-the-fly.
    Can be called from server.py after loading a saved KMeans model.
    """
    vec = vectorizer.transform([message])
    cluster_id = km_model.predict(vec)[0]
    return cluster_id


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Auto-detect dataset path relative to this file
    base_dir     = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "data", "dataset_500_messages.csv")

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        print("   Make sure dataset_500_messages.csv is in the data/ folder.")
        exit(1)

    # Run with K=5 (matches the 5 intent categories in the dataset)
    results, km_model, vectorizer = run_clustering(dataset_path, k=5)

    # ── Demo: classify a few live messages ────────────────────────────────────
    print("\n🧪 Live Classification Demo:")
    demo_messages = [
        "urgent help needed immediately",
        "thank you so much for everything",
        "how do I run the setup script",
        "something is broken please fix",
        "hello anyone there",
    ]
    for msg in demo_messages:
        cid = classify_new_message(msg, km_model, vectorizer)
        # Look up dominant intent for this cluster from results
        dominant = results["clusters"][cid]["dominant_intent"]
        print(f"  \"{msg}\"")
        print(f"   → Cluster {cid}  (dominant: {dominant})\n")

    # ── Save model for optional use by server.py ──────────────────────────────
    model_save_path = os.path.join(base_dir, "ml", "kmeans_model.pkl")
    with open(model_save_path, "wb") as f:
        pickle.dump({"km": km_model, "vec": vectorizer, "results": results}, f)
    print(f"📦 KMeans model saved → {model_save_path}")
    print("\n✅ Done! See data/cluster_results.json for full report.")
