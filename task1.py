import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import gridspec

matplotlib.use('TkAgg')

random_state = np.random.RandomState(42)

params = [
    (0.3451, 0.0376),
    (0.3473, 0.0367),
    (0.1262, 0.0473),
    (0.3759, 0.0439),
    (0.4605, 0.0258)
]

stream_x = []
stream_y = []
dists = []
drift_points = []
current_pos = 0

for i, (mu, sigma) in enumerate(params):
    ri = random_state.randint(-50, 51)
    ti = 2000 + ri

    samples = random_state.normal(mu, sigma, ti)
    labels = np.full(ti, i)

    stream_x.extend(samples)
    stream_y.extend(labels)
    dists.append(samples)

    current_pos += ti
    drift_points.append(current_pos)

stream_x = np.array(stream_x)

fig = plt.figure(figsize=(14, 5), tight_layout=True)
gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1])

ax1 = plt.subplot(gs[0])
ax2 = plt.subplot(gs[1])

ax1.plot(stream_x, label='Значення ознаки', alpha=0.7, color='#1f77b4', linewidth=0.5)
for cp in drift_points[:-1]:
    ax1.axvline(x=cp, color='red', linestyle='--', alpha=0.6, label='Точка дрейфу' if cp == drift_points[0] else "")

ax1.set_title("Синтетичний потік даних")
ax1.set_xlabel("Ітерації (N)")
ax1.set_ylabel("Значення x")
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

for i, dist_data in enumerate(dists):
    ax2.hist(dist_data, bins=30, alpha=0.6, label=f'Розп. {i+1}')

ax2.set_title("Гістограма розподілів")
ax2.set_xlabel("Значення")
ax2.set_ylabel("Частота")
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

plt.show()