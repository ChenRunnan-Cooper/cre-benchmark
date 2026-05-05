"""
Failure Taxonomy 模块: 基于 (TFI, AL) 二维聚类分析。

功能:
  - k-means + hierarchical 聚类
  - ARI 稳定性验证 (cross-algorithm + cross-k)
  - 外部效度: chi-square (cluster vs 模型族) + Kruskal-Wallis (cluster vs regret)
  - BH FDR 校正

输入: 每个 (模型, 资产, transition) 的 (TFI, AL) 二维向量
输出: 聚类标签, ARI 稳定性, 外部效度统计
"""

import numpy as np
from scipy.stats import chi2_contingency, kruskal
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


def run_taxonomy_clustering(
    tfi_values: np.ndarray,
    al_values: np.ndarray,
    model_labels: np.ndarray,
    k_range: list[int] = None,
) -> dict:
    """
    对 (TFI, AL) 二维向量进行聚类分析。

    参数:
        tfi_values: 每个样本的 TFI 值
        al_values: 每个样本的 AL 值
        model_labels: 每个样本的模型标签 (用于外部效度)
        k_range: 尝试的 k 值范围, 默认 [3, 4, 5]

    返回:
        dict 包含: 最佳 k, 聚类标签, ARI, silhouette, 外部效度
    """
    if k_range is None:
        k_range = [3, 4, 5]

    n_samples = len(tfi_values)
    if n_samples < max(k_range) + 1:
        return {"error": f"样本数 ({n_samples}) 不足以聚类"}

    # 标准化
    features = np.column_stack([tfi_values, al_values])
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # ===== K-Means: 在不同 k 上搜索最佳 silhouette =====
    kmeans_results = {}
    for k in k_range:
        if n_samples <= k:
            continue
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_km = km.fit_predict(features_scaled)
        sil = silhouette_score(features_scaled, labels_km)
        kmeans_results[k] = {
            "labels": labels_km,
            "silhouette": sil,
            "inertia": km.inertia_,
        }

    if not kmeans_results:
        return {"error": "无法完成 k-means 聚类"}

    best_k = max(kmeans_results, key=lambda k: kmeans_results[k]["silhouette"])
    best_km_labels = kmeans_results[best_k]["labels"]
    best_silhouette = kmeans_results[best_k]["silhouette"]

    # ===== Hierarchical 聚类 (用同一个 k) =====
    hc = AgglomerativeClustering(n_clusters=best_k)
    labels_hc = hc.fit_predict(features_scaled)

    # ===== DBSCAN (参考) =====
    dbscan = DBSCAN(eps=0.5, min_samples=max(3, n_samples // 20))
    labels_dbscan = dbscan.fit_predict(features_scaled)
    n_dbscan_clusters = len(set(labels_dbscan) - {-1})

    # ===== ARI 稳定性 =====
    ari_km_hc = adjusted_rand_score(best_km_labels, labels_hc)

    # Cross-k ARI: 比较 k-1 和 k+1 的 k-means 结果
    cross_k_ari = {}
    for k_compare in [best_k - 1, best_k + 1]:
        if k_compare in kmeans_results:
            ari_val = adjusted_rand_score(
                best_km_labels,
                kmeans_results[k_compare]["labels"]
            )
            cross_k_ari[f"k{best_k}_vs_k{k_compare}"] = ari_val

    ari_stable = ari_km_hc > 0.6

    # ===== 外部效度 =====
    external_validity = _compute_external_validity(
        best_km_labels, model_labels
    )

    # ===== 每个 cluster 的特征 =====
    cluster_profiles = {}
    for c in range(best_k):
        mask = best_km_labels == c
        cluster_profiles[f"cluster_{c}"] = {
            "n_samples": int(mask.sum()),
            "mean_tfi": float(np.mean(tfi_values[mask])),
            "std_tfi": float(np.std(tfi_values[mask])),
            "mean_al": float(np.mean(al_values[mask])),
            "std_al": float(np.std(al_values[mask])),
            "model_distribution": {
                m: int((model_labels[mask] == m).sum())
                for m in np.unique(model_labels)
            },
        }

    return {
        "best_k": best_k,
        "best_silhouette": float(best_silhouette),
        "kmeans_labels": best_km_labels.tolist(),
        "hierarchical_labels": labels_hc.tolist(),
        "dbscan_labels": labels_dbscan.tolist(),
        "n_dbscan_clusters": n_dbscan_clusters,
        "ari_kmeans_hierarchical": float(ari_km_hc),
        "ari_stable": ari_stable,
        "cross_k_ari": cross_k_ari,
        "cluster_profiles": cluster_profiles,
        "external_validity": external_validity,
        "silhouette_per_k": {
            k: float(r["silhouette"]) for k, r in kmeans_results.items()
        },
    }


def _compute_external_validity(
    cluster_labels: np.ndarray,
    model_labels: np.ndarray,
) -> dict:
    """
    外部效度: cluster vs 模型族的独立性检验。

    参数:
        cluster_labels: 聚类标签
        model_labels: 模型标签

    返回:
        chi-square 检验结果 + Cramer's V + BH FDR 校正
    """
    unique_clusters = sorted(set(cluster_labels))
    unique_models = sorted(set(model_labels))

    # 列联表
    contingency = np.zeros((len(unique_clusters), len(unique_models)), dtype=int)
    for i, c in enumerate(unique_clusters):
        for j, m in enumerate(unique_models):
            contingency[i, j] = int(((cluster_labels == c) & (model_labels == m)).sum())

    # Chi-square
    chi2, p_chi2, dof, expected = chi2_contingency(contingency)

    # Cramer's V
    n = len(cluster_labels)
    min_dim = min(len(unique_clusters), len(unique_models)) - 1
    cramers_v = float(np.sqrt(chi2 / (n * max(min_dim, 1))))

    # 多重检验校正 (单个 p 值时校正无意义, 但保持 API 一致性)
    p_values = [p_chi2]
    reject, corrected_p, _, _ = multipletests(p_values, method="fdr_bh")

    return {
        "chi2": float(chi2),
        "p_chi2": float(p_chi2),
        "dof": int(dof),
        "cramers_v": cramers_v,
        "contingency_table": contingency.tolist(),
        "cluster_names": [str(c) for c in unique_clusters],
        "model_names": [str(m) for m in unique_models],
        "bh_corrected_p": float(corrected_p[0]),
        "significant_at_005": bool(corrected_p[0] < 0.05),
    }


def compute_cluster_regret_association(
    cluster_labels: np.ndarray,
    regret_values: np.ndarray,
) -> dict:
    """
    Kruskal-Wallis 检验: cluster 与 regret 的关联性。

    参数:
        cluster_labels: 聚类标签
        regret_values: 每个样本的 regret (或 TFI 差值)

    返回:
        Kruskal-Wallis H, p 值, eta-squared
    """
    unique_clusters = sorted(set(cluster_labels))

    if len(unique_clusters) < 2:
        return {"error": "cluster 数不足"}

    groups = [regret_values[cluster_labels == c] for c in unique_clusters]
    groups = [g for g in groups if len(g) > 0]

    if len(groups) < 2:
        return {"error": "有效 group 数不足"}

    h_stat, p_value = kruskal(*groups)

    # Eta-squared (Kruskal-Wallis 效应量)
    n = len(regret_values)
    k = len(groups)
    eta_sq = float((h_stat - k + 1) / (n - k))

    return {
        "kruskal_h": float(h_stat),
        "p_value": float(p_value),
        "eta_squared": max(0, eta_sq),
        "n_groups": len(groups),
        "group_sizes": [len(g) for g in groups],
        "group_medians": [float(np.median(g)) for g in groups],
    }
