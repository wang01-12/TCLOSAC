# -*- coding: utf-8 -*-
"""
实验七  K-Means 与 SVM 结合：智能空调舒适度判断
参照论文 Boley & Cao, "Training Support Vector Machine using Adaptive
Clustering", SDM 2004 的 ClusterSVM 方法（简化版）。

流程：任务1 读取/划分/标准化 -> 任务2 全量SVM对比 -> 任务3 K-Means+SVM(k=100)
      -> 任务4 k=10/20/50/100/200 -> 任务5 画3张图
"""
import os
import time
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无界面也能出图
import matplotlib.pyplot as plt

# 中文字体：优先黑体/微软雅黑，避免图上中文显示成方块
from matplotlib import font_manager
for _f in ("simhei.ttf", "msyh.ttc", "simsun.ttc"):
    _p = os.path.join(r"C:\Windows\Fonts", _f)
    if os.path.exists(_p):
        font_manager.fontManager.addfont(_p)
        _name = font_manager.FontProperties(fname=_p).get_name()
        plt.rcParams["font.sans-serif"] = [_name, "SimHei", "Microsoft YaHei"]
        break
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "air_comfort.csv")
FIGDIR = os.path.join(HERE, "figures")
os.makedirs(FIGDIR, exist_ok=True)


def metrics(y_true, y_pred):
    """返回 (准确率, 精确率, 召回率, F1)，正类为 1（舒适）。"""
    return (accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            f1_score(y_true, y_pred, pos_label=1, zero_division=0))


# ---------------------------------------------------------------- 任务1
print("=" * 70)
print("任务1  读取数据、划分、标准化")
df = pd.read_csv(DATA)
X = df[["temperature", "humidity"]].values
y = df["comfort"].values
print(f"总条数: {len(df)}   舒适(1): {(y == 1).sum()}   不舒适(0): {(y == 0).sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # 用训练集 fit
X_test_s = scaler.transform(X_test)         # 测试集用同样的均值/方差
print(f"训练集: {len(X_train)}  其中 0类:{(y_train==0).sum()}  1类:{(y_train==1).sum()}")
print(f"测试集: {len(X_test)}")


# ---------------------------------------------------------------- 任务2
print("=" * 70)
print("任务2  全部训练集直接训练 SVM（对比模型）")
t0 = time.time()
svm_full = SVC(kernel="rbf", C=1)
svm_full.fit(X_train_s, y_train)
t_full = time.time() - t0
pred_full = svm_full.predict(X_test_s)
acc_f, pre_f, rec_f, f1_f = metrics(y_test, pred_full)
n_sv_full = svm_full.n_support_.sum()
print(f"训练样本数: {len(X_train_s)}   训练时间: {t_full:.4f}s")
print(f"支持向量个数: {n_sv_full}  (0类:{svm_full.n_support_[0]}  1类:{svm_full.n_support_[1]})")
print(f"准确率:{acc_f:.4f}  精确率:{pre_f:.4f}  召回率:{rec_f:.4f}  F1:{f1_f:.4f}")


# ---------------------------------------------------------------- 任务3
def kmeans_svm(k, do_print=False):
    """按流程图实现 K-Means + SVM，返回各阶段时间、样本数与三个模型的指标。"""
    # 1. 按标签分两类，各自聚类；同时保存每簇的原始样本
    t_cluster = time.time()
    centers, center_labels = [], []
    members_by_cluster = []      # 每个元素是该簇成员在训练集中的下标
    offset = 0
    for lab in (0, 1):
        idx_lab = np.where(y_train == lab)[0]
        Xi = X_train_s[idx_lab]
        km = KMeans(n_clusters=k, n_init=1, random_state=0)
        km.fit(Xi)
        centers.append(km.cluster_centers_)
        center_labels.append(np.full(k, lab))
        for j in range(k):
            members_by_cluster.append(idx_lab[km.labels_ == j])
        offset += k
    centers = np.vstack(centers)                       # 2k 个簇中心
    center_labels = np.concatenate(center_labels)
    t_cluster = time.time() - t_cluster

    # 2 & 3. 第一次训练：只用 2k 个簇中心
    t_first = time.time()
    svm1 = SVC(kernel="rbf", C=1)
    svm1.fit(centers, center_labels)
    t_first = time.time() - t_first
    pred1 = svm1.predict(X_test_s)
    m1 = metrics(y_test, pred1)
    sup_idx = svm1.support_                            # 支持向量(簇中心)的下标
    n_sv_center = len(sup_idx)
    n_sv_0 = (center_labels[sup_idx] == 0).sum()
    n_sv_1 = (center_labels[sup_idx] == 1).sum()
    is_sv_center = np.zeros(2 * k, dtype=bool)
    is_sv_center[sup_idx] = True

    # 4 & 5. 取回样本 + 6. 第二次训练（时间合并：取回 + 第二次训练）
    t_second = time.time()
    kept_samples, kept_labels = [], []
    n_recall = n_center_only = 0
    for j in range(2 * k):
        if is_sv_center[j]:
            idx = members_by_cluster[j]
            kept_samples.append(X_train_s[idx])
            kept_labels.append(y_train[idx])
            n_recall += len(idx)
        else:
            kept_samples.append(centers[j][None, :])
            kept_labels.append(np.array([center_labels[j]]))
            n_center_only += 1
    X_second = np.vstack(kept_samples)
    y_second = np.concatenate(kept_labels)
    svm2 = SVC(kernel="rbf", C=1)
    svm2.fit(X_second, y_second)
    t_second = time.time() - t_second
    pred2 = svm2.predict(X_test_s)
    m2 = metrics(y_test, pred2)

    t_total = t_cluster + t_first + t_second           # 从聚类开始到第二次训练结束
    return dict(k=k, n_centers=2 * k, n_sv_center=n_sv_center,
                n_sv0=n_sv_0, n_sv1=n_sv_1, n_second=len(X_second),
                n_recall=n_recall, n_center_only=n_center_only,
                t_cluster=t_cluster, t_first=t_first,
                t_second=t_second, t_total=t_total,
                m1=m1, m2=m2, svm2=svm2,
                centers=centers, center_labels=center_labels,
                is_sv_center=is_sv_center)


print("=" * 70)
print("任务3  K-Means + SVM (k = 100)")
r100 = kmeans_svm(100, do_print=True)
print(f"簇中心总数: {r100['n_centers']}")
print(f"第一次训练: 支持向量簇中心 {r100['n_sv_center']} 个 "
      f"(0类:{r100['n_sv0']}  1类:{r100['n_sv1']})")
print(f"取回原始样本 {r100['n_recall']} 条, 只留中心的簇 {r100['n_center_only']} 个")
print(f"第二次训练样本数: {r100['n_second']}")
print(f"时间: 聚类 {r100['t_cluster']:.4f}s  第一次训练 {r100['t_first']:.4f}s  "
      f"取回+第二次训练 {r100['t_second']:.4f}s  总时间 {r100['t_total']:.4f}s")
print("三个模型在测试集上的表现 (准确率/精确率/召回率/F1):")
print(f"  全部数据SVM       : {acc_f:.4f} {pre_f:.4f} {rec_f:.4f} {f1_f:.4f}")
print(f"  第一次(仅中心)    : {r100['m1'][0]:.4f} {r100['m1'][1]:.4f} "
      f"{r100['m1'][2]:.4f} {r100['m1'][3]:.4f}")
print(f"  第二次(KMeans+SVM): {r100['m2'][0]:.4f} {r100['m2'][1]:.4f} "
      f"{r100['m2'][2]:.4f} {r100['m2'][3]:.4f}")


# ---------------------------------------------------------------- 任务4
print("=" * 70)
print("任务4  k 取不同值")
ks = [10, 20, 50, 100, 200]
rows = []
for k in ks:
    r = kmeans_svm(k) if k != 100 else r100
    rows.append(r)
    print(f"k={k:>3}  支持向量/中心:{r['n_sv_center']:>3}/{r['n_centers']:<3}  "
          f"第二次样本:{r['n_second']:>6}  总时间:{r['t_total']:.4f}s  F1:{r['m2'][3]:.4f}")
print(f"全部数据直接训练          第二次样本:{len(X_train_s):>6}  "
      f"总时间:{t_full:.4f}s  F1:{f1_f:.4f}")


# ---------------------------------------------------------------- 缓存绘图所需数据
# 保存绘图所需的模型/数据到 npz，供 plot_only.py 秒级重画（不重复训练）
X_train_raw, X_test_raw = X_train, X_test   # 原始单位坐标，供画图用
cache = os.path.join(HERE, "plot_cache.npz")
np.savez_compressed(
    cache,
    X_train_raw=X_train_raw, X_train_s=X_train_s, y_train=y_train,
    X_test_raw=X_test_raw, X_test_s=X_test_s, y_test=y_test,
    n_sv_full=n_sv_full, t_full=t_full, f1_f=f1_f, acc_f=acc_f,
    pre_f=pre_f, rec_f=rec_f,
    centers100=r100["centers"], center100_lab=r100["center_labels"],
    is_sv100=r100["is_sv_center"],
    centers100_raw=np.vstack([
        np.array([X_train_raw[idx_lab][km100_lab.labels_ == j].mean(axis=0)
                  for j in range(100)])
        for idx_lab, km100_lab in [
            (np.where(y_train == lab)[0],
             KMeans(n_clusters=100, n_init=1, random_state=0).fit(
                 X_train_s[np.where(y_train == lab)[0]])) for lab in (0, 1)]]),
    ks=np.array(ks), times=np.array([r["t_total"] for r in rows]),
    f1s=np.array([r["m2"][3] for r in rows]),
    scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
    m2_100=r100["m2"], t100=r100["t_total"],
)
print(f"[缓存] 绘图数据已保存: {cache}")

# ---------------------------------------------------------------- 任务5 画图
print("=" * 70)
print("任务5  画图")
X_train_raw, X_test_raw = X_train, X_test

# 图1  簇中心和支持向量 (k=100)：簇中心还原到原始单位（用簇内样本均值）
plt.figure(figsize=(7, 6))
idx = np.random.RandomState(0).choice(len(X_train_raw),
                                      min(3000, len(X_train_raw)), replace=False)
plt.scatter(X_train_raw[idx, 0], X_train_raw[idx, 1],
            c="lightgray", s=6, label="训练样本(抽样)")
# 重新按 k=100 聚类以拿到簇标签（确定性，与 r100 相同）
centers100_raw = []
center100_lab = []
for lab in (0, 1):
    idx_lab = np.where(y_train == lab)[0]
    km = KMeans(n_clusters=100, n_init=1, random_state=0).fit(X_train_s[idx_lab])
    centers100_raw.append(np.array([X_train_raw[idx_lab][km.labels_ == j].mean(axis=0)
                                    for j in range(100)]))
    center100_lab.append(np.full(100, lab))
centers100_raw = np.vstack(centers100_raw)
center100_lab = np.concatenate(center100_lab)
idx_sv = np.where(r100["is_sv_center"])[0]
for lab, color, marker in ((0, "tab:blue", "o"), (1, "tab:red", "^")):
    m = center100_lab == lab
    plt.scatter(centers100_raw[m, 0], centers100_raw[m, 1],
                c=color, marker=marker, edgecolors="k", s=45,
                label=f"簇中心(类{lab})")
plt.scatter(centers100_raw[idx_sv, 0], centers100_raw[idx_sv, 1],
            facecolors="none", edgecolors="gold", linewidths=2, s=170,
            label="支持向量簇中心")
plt.xlabel("室内温度 (℃)")
plt.ylabel("相对湿度 (%)")
plt.title("图1  簇中心与支持向量 (k=100)")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "图1_簇中心和支持向量.png"), dpi=150)
plt.close()

# 图2  分类区域对比（横轴温度、纵轴湿度，原始单位）
def plot_boundary(ax, clf, title):
    xs = np.linspace(X_train_raw[:, 0].min() - 1, X_train_raw[:, 0].max() + 1, 300)
    ys = np.linspace(X_train_raw[:, 1].min() - 2, X_train_raw[:, 1].max() + 2, 300)
    xx, yy = np.meshgrid(xs, ys)
    grid_s = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
    zz = clf.predict(grid_s).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.25, cmap=plt.cm.coolwarm)
    ax.scatter(X_test_raw_sample[:, 0], X_test_raw_sample[:, 1],
               c=y_test_sample, cmap=plt.cm.coolwarm, s=10,
               edgecolors="k", linewidths=0.2)
    ax.set_xlabel("室内温度 (℃)")
    ax.set_ylabel("相对湿度 (%)")
    ax.set_title(title, fontsize=10)

sidx = np.random.RandomState(1).choice(len(X_test), min(2000, len(X_test)), replace=False)
X_test_raw_sample, y_test_sample = X_test_raw[sidx], y_test[sidx]
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plot_boundary(axes[0], svm_full,
              f"全部数据SVM\n训练时间 {t_full:.2f}s, F1 {f1_f:.3f}")
plot_boundary(axes[1], r100["svm2"],
              f"K-Means+SVM (k=100)\n总时间 {r100['t_total']:.2f}s, F1 {r100['m2'][3]:.3f}")
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "图2_分类区域对比.png"), dpi=150)
plt.close()

# 图3  k 的影响
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
times = [r["t_total"] for r in rows]
f1s = [r["m2"][3] for r in rows]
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

print(f"3 张图已保存到: {FIGDIR}")
print("=" * 70)
print("全部完成")
