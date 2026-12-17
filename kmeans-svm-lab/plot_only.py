# -*- coding: utf-8 -*-
"""只重画3张图：读取 main.py 运行时保存的 plot_cache.npz，不重复长时间训练。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.svm import SVC

# 中文字体
for _f in ("simhei.ttf", "msyh.ttc", "simsun.ttc"):
    _p = os.path.join(r"C:\Windows\Fonts", _f)
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
        _name = font_manager.FontProperties(fname=_p).get_name()
        plt.rcParams["font.sans-serif"] = [_name, "SimHei", "Microsoft YaHei"]
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")
os.makedirs(FIGDIR, exist_ok=True)
c = np.load(os.path.join(HERE, "plot_cache.npz"))

X_train_raw, X_train_s, y_train = c["X_train_raw"], c["X_train_s"], c["y_train"]
X_test_raw, X_test_s, y_test = c["X_test_raw"], c["X_test_s"], c["y_test"]
scaler_mean, scaler_scale = c["scaler_mean"], c["scaler_scale"]
centers100_raw, center100_lab = c["centers100_raw"], c["center100_lab"]
is_sv100 = c["is_sv100"]
ks, times, f1s = c["ks"], c["times"], c["f1s"]
t_full, f1_f, t100, m2_100 = float(c["t_full"]), float(c["f1_f"]), float(c["t100"]), c["m2_100"]

# 重建绘图需要的两个模型（数据少，秒级）
svm_full = SVC(kernel="rbf", C=1).fit(X_train_s, y_train)
centers100 = c["centers100"]
svm_second = SVC(kernel="rbf", C=1).fit(centers100[is_sv100], center100_lab[is_sv100])

# 图1  簇中心和支持向量
plt.figure(figsize=(7, 6))
idx = np.random.RandomState(0).choice(len(X_train_raw), min(3000, len(X_train_raw)), replace=False)
plt.scatter(X_train_raw[idx, 0], X_train_raw[idx, 1], c="lightgray", s=6, label="训练样本(抽样)")
for lab, color, marker in ((0, "tab:blue", "o"), (1, "tab:red", "^")):
    m = center100_lab == lab
    plt.scatter(centers100_raw[m, 0], centers100_raw[m, 1], c=color, marker=marker,
                edgecolors="k", s=45, label=f"簇中心(类{lab})")
idx_sv = np.where(is_sv100)[0]
plt.scatter(centers100_raw[idx_sv, 0], centers100_raw[idx_sv, 1],
            facecolors="none", edgecolors="gold", linewidths=2, s=170, label="支持向量簇中心")
plt.xlabel("室内温度 (℃)"); plt.ylabel("相对湿度 (%)")
plt.title("图1  簇中心与支持向量 (k=100)")
plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "图1_簇中心和支持向量.png"), dpi=150)
plt.close()

# 图2  分类区域对比
def plot_boundary(ax, clf, title):
    xs = np.linspace(X_train_raw[:, 0].min() - 1, X_train_raw[:, 0].max() + 1, 300)
    ys = np.linspace(X_train_raw[:, 1].min() - 2, X_train_raw[:, 1].max() + 2, 300)
    xx, yy = np.meshgrid(xs, ys)
    grid_raw = np.c_[xx.ravel(), yy.ravel()]
    grid_s = (grid_raw - scaler_mean) / scaler_scale
    zz = clf.predict(grid_s).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, cmap=plt.cm.coolwarm)
    ax.scatter(X_test_raw_sample[:, 0], X_test_raw_sample[:, 1], c=y_test_sample,
               cmap=plt.cm.coolwarm, s=10, edgecolors="k", linewidths=0.2)
    ax.set_xlabel("室内温度 (℃)"); ax.set_ylabel("相对湿度 (%)")
    ax.set_title(title, fontsize=10)

sidx = np.random.RandomState(1).choice(len(X_test), min(2000, len(X_test)), replace=False)
X_test_raw_sample, y_test_sample = X_test_raw[sidx], y_test[sidx]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_boundary(axes[0], svm_full, f"全部数据SVM\n训练时间 {t_full:.1f}s, F1 {f1_f:.3f}")
plot_boundary(axes[1], svm_second, f"K-Means+SVM (k=100)\n总时间 {t100:.1f}s, F1 {float(m2_100[3]):.3f}")
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "图2_分类区域对比.png"), dpi=150)
plt.close()

# 图3  k 的影响
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(ks, times, "o-", color="tab:blue", label="K-Means+SVM")
axes[0].axhline(t_full, ls="--", color="tab:red", label="全部数据SVM")
axes[0].set_xlabel("k"); axes[0].set_ylabel("总时间 (s)")
axes[0].set_title("总时间随 k 变化"); axes[0].legend(fontsize=8)
axes[1].plot(ks, f1s, "o-", color="tab:blue", label="K-Means+SVM")
axes[1].axhline(f1_f, ls="--", color="tab:red", label="全部数据SVM")
axes[1].set_xlabel("k"); axes[1].set_ylabel("F1")
axes[1].set_title("F1 随 k 变化"); axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "图3_k的影响.png"), dpi=150)
plt.close()
print("3 张图已重画(中文字体正常):", FIGDIR)
