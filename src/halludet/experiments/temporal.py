import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from halludet.reporting import save_plot

def experiment_3_temporal(feats, labels):
    print("\n=== Experiment 3 — Temporal Precedence ===")

    hallu_positions = np.where(labels == 1)[0]
    onsets = np.array([p for p in hallu_positions if p == 0 or labels[p - 1] == 0])

    offsets    = [-3, -2, -1, 0, 1]
    T          = len(labels)
    metric_keys = ["entropy", "ig", "kl", "conf_drop", "sem_ent"]
    profile    = {off: {k: np.array([]) for k in metric_keys} for off in offsets}

    for off in offsets:
        pos   = onsets + off
        valid = pos[(pos >= 0) & (pos < T)]
        for k in metric_keys:
            profile[off][k] = feats[k][valid]

    header = f"  {'Pos':<12}" + "".join(f"{k:>13}" for k in metric_keys)
    print(header)
    for off in offsets:
        row_vals  = [np.mean(profile[off][k]) if len(profile[off][k]) > 0 else 0.0
                     for k in metric_keys]
        label_str = f"t{off:+d}" if off != 0 else "t (onset)"
        print(f"  {label_str:<12}" + "".join(f"{v:>13.4f}" for v in row_vals))

    print("\n  Mann-Whitney U (position vs. faithful baseline, alternative='greater'):")
    faithful_vals = {k: feats[k][labels == 0] for k in metric_keys}
    for k in metric_keys:
        print(f"    Metric: {k}")
        for off in offsets:
            t_vals = profile[off][k]
            if len(t_vals) < 2:
                continue
            stat, p = mannwhitneyu(t_vals, faithful_vals[k], alternative="greater")
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"      t{off:+d}  U={stat:.0f}  p={p:.4f}  {sig}")

    plt.figure(figsize=(10, 6))
    for k in metric_keys:
        means = [np.mean(profile[off][k]) if len(profile[off][k]) > 0 else 0.0
                 for off in offsets]
        plt.plot(offsets, means, marker="o", label=k)
    plt.title("Experiment 3: Temporal Precedence of Uncertainty Metrics")
    plt.xlabel("Position Relative to Hallucination Onset (t)")
    plt.ylabel("Mean Metric Score")
    plt.xticks(offsets, [f"t{o:+d}" if o != 0 else "t" for o in offsets])
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    save_plot("experiment_3_plot.png")
