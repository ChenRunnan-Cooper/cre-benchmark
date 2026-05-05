#!/usr/bin/env python3
"""
Failure Taxonomy 聚类分析。

基于 AL 分析完成后的 (TFI, AL) 二维数据, 运行:
  1. k-means + hierarchical 聚类
  2. ARI 稳定性验证
  3. 外部效度 (cluster vs 模型族)
  4. 可视化: TFI-AL 散点 + cluster 着色

前置依赖: results/per_stock_analysis.json + results/al_analysis.json

运行: python experiments/taxonomy/run_taxonomy.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cre.taxonomy import run_taxonomy_clustering, compute_cluster_regret_association

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"


def load_json(filename):
    """读取 results 目录下的 JSON 文件。"""
    with open(RESULTS_DIR / filename) as f:
        return json.load(f)


def assemble_tfi_al_data(per_stock, al_data):
    """
    从 per_stock_analysis 和 al_analysis 中组装 (TFI, AL) 二维数据。

    每个样本 = (模型, 资产, transition)。

    返回:
        tfi_values, al_values, model_labels, asset_labels, transition_labels
    """
    models = per_stock["config"]["models"]
    al_config = al_data["config"]
    n_transitions = al_config["n_transitions"]
    default_threshold = "1.5"

    tfi_list = []
    al_list = []
    model_list = []
    asset_list = []
    transition_list = []

    for model_name in models:
        if model_name not in al_data["per_stock_detail"]:
            continue

        for stock_name in per_stock["per_stock_detail"]:
            stock_detail = per_stock["per_stock_detail"][stock_name]
            if model_name not in stock_detail:
                continue

            tfi_val = stock_detail[model_name]["tfi"]
            if np.isnan(tfi_val):
                continue

            # 从 AL 数据中获取每个 transition 的 AL 值
            al_stock = al_data["per_stock_detail"].get(model_name, {}).get(stock_name, {})

            for t_idx in range(n_transitions):
                t_key = f"T{t_idx}"
                t_entry = al_stock.get(t_key, {})

                if "al_values" not in t_entry:
                    continue

                al_val = t_entry["al_values"].get(default_threshold)
                if al_val is None:
                    continue

                tfi_list.append(tfi_val)
                al_list.append(al_val)
                model_list.append(model_name)
                asset_list.append(stock_name)
                transition_list.append(t_idx)

    return (
        np.array(tfi_list),
        np.array(al_list, dtype=float),
        np.array(model_list),
        np.array(asset_list),
        np.array(transition_list),
    )


def plot_taxonomy_scatter(tfi, al, cluster_labels, model_labels, save_path):
    """
    TFI vs AL 散点图, 按 cluster 着色, 按模型标记形状。
    """
    fig, ax = plt.subplots(figsize=(10, 7))

    unique_clusters = sorted(set(cluster_labels))
    unique_models = sorted(set(model_labels))

    cluster_colors = plt.cm.Set2(np.linspace(0, 1, max(len(unique_clusters), 3)))
    model_markers = {"chronos-t5-tiny": "o", "chronos-t5-base": "s", "arima": "^", "ets": "D"}

    for c_idx, cluster in enumerate(unique_clusters):
        for model in unique_models:
            mask = (np.array(cluster_labels) == cluster) & (np.array(model_labels) == model)
            if not mask.any():
                continue

            marker = model_markers.get(model, "o")
            ax.scatter(
                tfi[mask], al[mask],
                c=[cluster_colors[c_idx]],
                marker=marker,
                s=40, alpha=0.7,
                label=f"C{cluster}-{model}" if c_idx == 0 else "",
            )

    # 简化图例: 只显示 cluster 和 model 分别的图例
    from matplotlib.lines import Line2D
    cluster_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cluster_colors[i],
               markersize=10, label=f"Cluster {c}")
        for i, c in enumerate(unique_clusters)
    ]
    model_handles = [
        Line2D([0], [0], marker=model_markers.get(m, "o"), color="gray",
               linestyle="None", markersize=8,
               label=m.replace("chronos-t5-", "Chr-"))
        for m in unique_models
    ]
    ax.legend(handles=cluster_handles + model_handles, loc="upper right", fontsize=9)

    ax.set_xlabel("TFI (Transition Fragility Index)")
    ax.set_ylabel("AL (Adaptation Lag, steps)")
    ax.set_title("Failure Taxonomy: TFI vs AL Clustering")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Taxonomy scatter saved: {save_path}")


def main():
    """运行 taxonomy 分析。"""
    print("=" * 60)
    print("Failure Taxonomy 聚类分析")
    print("=" * 60)

    # 加载数据
    print("\n加载数据...")
    per_stock = load_json("per_stock_analysis.json")
    al_data = load_json("al_analysis.json")
    print("  数据加载完成")

    # 组装 (TFI, AL) 数据
    print("\n组装 (TFI, AL) 数据...")
    tfi, al, models, assets, transitions = assemble_tfi_al_data(per_stock, al_data)
    print(f"  样本数: {len(tfi)}")
    print(f"  模型: {sorted(set(models))}")
    print(f"  资产: {len(set(assets))}")

    if len(tfi) < 10:
        print("样本数不足, 跳过聚类")
        return

    # 运行聚类
    print("\n运行聚类...")
    result = run_taxonomy_clustering(tfi, al, models, k_range=[3, 4, 5])

    if "error" in result:
        print(f"  聚类失败: {result['error']}")
        return

    print(f"  最佳 k: {result['best_k']}")
    print(f"  Silhouette: {result['best_silhouette']:.3f}")
    print(f"  ARI (k-means vs hierarchical): {result['ari_kmeans_hierarchical']:.3f}")
    print(f"  ARI 稳定: {'Yes' if result['ari_stable'] else 'No (< 0.6)'}")

    # Cluster profiles
    print("\n  Cluster profiles:")
    for c_name, profile in result["cluster_profiles"].items():
        print(f"    {c_name}: n={profile['n_samples']}, "
              f"TFI={profile['mean_tfi']:.3f}±{profile['std_tfi']:.3f}, "
              f"AL={profile['mean_al']:.1f}±{profile['std_al']:.1f}")
        print(f"      models: {profile['model_distribution']}")

    # 外部效度
    ev = result["external_validity"]
    print(f"\n  外部效度:")
    print(f"    Chi-square: {ev['chi2']:.2f} (p={ev['p_chi2']:.4f})")
    print(f"    Cramer's V: {ev['cramers_v']:.3f}")
    print(f"    BH corrected p: {ev['bh_corrected_p']:.4f}")
    print(f"    显著 (p<0.05): {'Yes' if ev['significant_at_005'] else 'No'}")

    # 可视化
    print("\n生成可视化...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_taxonomy_scatter(
        tfi, al, result["kmeans_labels"], models,
        FIGURES_DIR / "fig8_taxonomy_scatter.pdf"
    )

    # 保存结果
    output = {
        "config": {
            "n_samples": len(tfi),
            "n_models": len(set(models)),
            "n_assets": len(set(assets)),
            "n_transitions": len(set(transitions)),
        },
        "clustering": {
            "best_k": result["best_k"],
            "best_silhouette": result["best_silhouette"],
            "silhouette_per_k": result["silhouette_per_k"],
            "ari_kmeans_hierarchical": result["ari_kmeans_hierarchical"],
            "ari_stable": result["ari_stable"],
            "cross_k_ari": result["cross_k_ari"],
            "n_dbscan_clusters": result["n_dbscan_clusters"],
        },
        "cluster_profiles": result["cluster_profiles"],
        "external_validity": result["external_validity"],
    }

    output_path = RESULTS_DIR / "taxonomy_analysis.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n结果保存到 {output_path}")


if __name__ == "__main__":
    main()
