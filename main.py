import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import gridspec
from river import naive_bayes, tree, linear_model, metrics, compose, preprocessing

matplotlib.use('TkAgg')

random_state = np.random.RandomState(42)

params = [
    (0.3451, 0.0376),
    (0.3473, 0.0367),
    (0.1262, 0.0473),
    (0.3759, 0.0439),
    (0.4605, 0.0258)
]

full_stream_x = []
full_stream_river = []
dists_data = [[] for _ in range(5)]
drift_points = []
current_pos = 0

for cycle in range(2):
    for i, (mu, sigma) in enumerate(params):
        ri = random_state.randint(-50, 51)
        ti = 2000 + ri

        samples = random_state.normal(mu, sigma, ti)

        full_stream_x.extend(samples)
        for s in samples:
            full_stream_river.append(({'x': s}, i))

        dists_data[i].extend(samples)

        current_pos += ti
        if current_pos < 20000:
            drift_points.append(current_pos)

full_stream_x = np.array(full_stream_x[:20000])
full_stream_river = full_stream_river[:20000]

fig1 = plt.figure(figsize=(14, 5), tight_layout=True)
gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1])

ax1 = plt.subplot(gs[0])
ax2 = plt.subplot(gs[1])

ax1.plot(full_stream_x, label='Значення ознаки', alpha=0.7, color='#1f77b4', linewidth=0.5)
for cp in drift_points:
    ax1.axvline(x=cp, color='red', linestyle='--', alpha=0.6)
ax1.set_title("Синтетичний потік даних (20 000 ітерацій)")
ax1.set_xlabel("Ітерації (N)")
ax1.set_ylabel("Значення x")
ax1.grid(True, alpha=0.3)

for i, dist_data in enumerate(dists_data):
    ax2.hist(dist_data, bins=30, alpha=0.6, label=f'Розп. {i+1}')
ax2.set_title("Гістограма розподілів")
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

models = {
    "Naive Bayes": naive_bayes.GaussianNB(),
    "Hoeffding Tree": tree.HoeffdingTreeClassifier(
        grace_period=100,
        delta=1e-7
    ),
    "SGD Perceptron": compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.Perceptron()
    ),
    "IELM": compose.Pipeline(
        preprocessing.StandardScaler(),
        linear_model.LogisticRegression(optimizer=None)
    )
}

results = {name: [] for name in models}
accuracy_metrics = {name: metrics.Accuracy() for name in models}

print("-" * 85)
print(f"{'Iter':<7} | {'Naive Bayes':<12} | {'Hoeffding':<12} | {'Perceptron':<12} | {'IELM':<12}")
print("-" * 85)

for i, (x, y) in enumerate(full_stream_river):
    for name, model in models.items():
        y_pred = model.predict_one(x)
        if y_pred is not None:
            accuracy_metrics[name].update(y, y_pred)

        model.learn_one(x, y)

        if i % 10 == 0:
            results[name].append(accuracy_metrics[name].get())

    if i % 500 == 0 or i == 19999:
        row = (f"{i:<7} | "
               f"{accuracy_metrics['Naive Bayes'].get():.4f}       | "
               f"{accuracy_metrics['Hoeffding Tree'].get():.4f}       | "
               f"{accuracy_metrics['SGD Perceptron'].get():.4f}       | "
               f"{accuracy_metrics['IELM'].get():.4f}")
        print(row)

print("-" * 85)

plt.figure(figsize=(12, 6))
for name, history in results.items():
    x_axis = np.arange(0, len(history) * 10, 10)
    plt.plot(x_axis, history, label=name)

for cp in drift_points:
    plt.axvline(x=cp, color='gray', linestyle=':', alpha=0.5)

plt.title("Точність класифікації в умовах концептуального дрейфу")
plt.xlabel("Ітерації")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(0, 1)

plt.show()