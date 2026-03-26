import numpy as np
import time
from river import naive_bayes, tree, linear_model, metrics, compose, preprocessing, neighbors

random_state = np.random.RandomState(42)
full_stream_river = []
for _ in range(2):
    for i in range(5):
        ti = 2000 + random_state.randint(-50, 51)
        if i == 0: samples = random_state.normal(0.3451, 0.0376, ti)
        elif i == 1: samples = random_state.normal(0.3473, 0.0367, ti)
        elif i == 2: samples = random_state.uniform(0.05, 0.20, ti)
        elif i == 3: samples = random_state.exponential(0.3759, ti)
        else: samples = random_state.laplace(0.4605, 0.0258, ti)
        for s in samples: full_stream_river.append(({'x': s}, i))

full_stream_river = full_stream_river[:20000]

models = {
    "Naive Bayes": naive_bayes.GaussianNB(),
    "Hoeffding Tree": tree.HoeffdingTreeClassifier(grace_period=100, delta=1e-7),
    "SGD Perceptron": compose.Pipeline(preprocessing.StandardScaler(), linear_model.Perceptron()),
    "IELM": compose.Pipeline(preprocessing.StandardScaler(), linear_model.LogisticRegression(optimizer=None)),
    "KNN (k=5)": neighbors.KNNClassifier(n_neighbors=5)
}

accuracy_metrics = {name: metrics.Accuracy() for name in models}
timers = {name: 0.0 for name in models}

for x, y in full_stream_river:
    for name, model in models.items():
        start_time = time.perf_counter()

        y_pred = model.predict_one(x)
        if y_pred is not None:
            accuracy_metrics[name].update(y, y_pred)
        model.learn_one(x, y)

        timers[name] += (time.perf_counter() - start_time)

print("\n" + "="*70)
print(f"{'Алгоритм':<18} | {'Точність':<12} | {'Час в секундах':<15} | {'Мікросекунд на ітерацію':<10}")
print("-" * 70)

for name in models:
    total_time = timers[name]
    avg_speed = (total_time / 20000) * 1_000_000
    acc = accuracy_metrics[name].get()
    print(f"{name:<18} | {acc:<12.4f} | {total_time:<15.4f} | {avg_speed:<10.2f}")
print("="*70)