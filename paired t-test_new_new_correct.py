import os
import numpy as np
import pandas as pd
from scipy import stats

# ====================== 0) k-fold corrected paired t-test ======================
def corrected_kfold_paired_ttest(a, b, k=None, alternative="two-sided", eps=1e-12):
    """
    Corrected paired t-test for single k-fold cross-validation (Nadeau & Bengio / Bouckaert & Frank style).

    Args:
        a, b (array-like): fold-wise metric values for method A and B (same folds)
        k (int): number of folds (default: len(a))
        alternative (str): "two-sided" | "greater" | "less"
            - "two-sided": H1: mean(a-b) != 0
            - "greater"  : H1: mean(a-b) > 0   (A > B)
            - "less"     : H1: mean(a-b) < 0   (A < B)
        eps (float): small number to avoid division by zero

    Returns:
        t_stat (float): corrected t-statistic
        p_val  (float): corrected p-value
        d_bar  (float): mean difference (a-b)
        se     (float): corrected standard error of the mean difference
        df     (int)  : degrees of freedom (= k-1)
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape (same folds).")

    if k is None:
        k = len(a)
    if len(a) != k:
        raise ValueError("len(a) must equal k.")

    if k < 2:
        raise ValueError("k must be >= 2 to compute variance / df.")

    # fold-wise paired differences
    d = a - b
    d_bar = d.mean()
    s2 = d.var(ddof=1)  # sample variance of differences

    # k-fold correction factor: (1/k + 1/(k-1))
    correction = (1.0 / k) + (1.0 / (k - 1))
    se = np.sqrt(correction * s2)

    df = k - 1

    # Handle degenerate variance (all differences nearly identical)
    if se < eps or np.isclose(se, 0.0):
        if np.isclose(d_bar, 0.0):
            t_stat = 0.0
            p_val = 1.0
        else:
            t_stat = np.inf if d_bar > 0 else -np.inf
            p_val = 0.0
        return t_stat, p_val, d_bar, se, df

    t_stat = d_bar / se

    # Compute p-value based on alternative
    if alternative == "two-sided":
        p_val = 2.0 * stats.t.sf(np.abs(t_stat), df)
    elif alternative == "greater":
        # H1: mean(a-b) > 0
        p_val = stats.t.sf(t_stat, df)
    elif alternative == "less":
        # H1: mean(a-b) < 0
        p_val = stats.t.cdf(t_stat, df)
    else:
        raise ValueError('alternative must be "two-sided", "greater", or "less".')

    return t_stat, p_val, d_bar, se, df


# ====================== 1) Excel 路径 ======================
xlsx_path = r"C:\Users\qch19\Pin_array_optimization\paired_t_test_input.xlsx"

if not os.path.exists(xlsx_path):
    raise FileNotFoundError(f"File not found: {xlsx_path}")

# ====================== 2) 读取 E~I 列（Recall~AUPRC） ======================
dff = pd.read_excel(xlsx_path, sheet_name=0, usecols="E:I", header=None, engine="openpyxl")

# 你原来的约定：proposed 在第2-6行（iloc 1:6），resnet 在第7-11行（iloc 6:11）
proposed_block = dff.iloc[1:6, :]   # 5 行 × 5 列
resnet_block   = dff.iloc[6:11, :]  # 5 行 × 5 列

proposed_block = proposed_block.to_numpy(dtype=float)
resnet_block   = resnet_block.to_numpy(dtype=float)

# ====================== 3) 分配到各个变量（可保留，也可直接用列索引） ======================
proposed_recall    = proposed_block[:, 0]
proposed_precision = proposed_block[:, 1]
proposed_f1score   = proposed_block[:, 2]
proposed_accuracy  = proposed_block[:, 3]
proposed_auprc     = proposed_block[:, 4]

resnet50_recall    = resnet_block[:, 0]
resnet50_precision = resnet_block[:, 1]
resnet50_f1score   = resnet_block[:, 2]
resnet50_accuracy  = resnet_block[:, 3]
resnet50_auprc     = resnet_block[:, 4]

# ====================== 4) 统一做 corrected paired t-test 并输出 ======================
alternative = "two-sided"  # "two-sided" | "greater" | "less"

metrics = [
    ("Recall",    proposed_recall,    resnet50_recall),
    ("Precision", proposed_precision, resnet50_precision),
    ("F1score",   proposed_f1score,   resnet50_f1score),
    ("Accuracy",  proposed_accuracy,  resnet50_accuracy),
    ("AUPRC",     proposed_auprc,     resnet50_auprc),
]

k = len(proposed_recall)  # 一般是 5

print("==== Corrected paired t-test (k-fold CV correction) ====")
print(f"alternative = {alternative}, k = {k}, df = {k-1}")
print("--------------------------------------------------------")

for name, a, b in metrics:
    t, p, d_bar, se, df = corrected_kfold_paired_ttest(a, b, k=k, alternative=alternative)

    # 你要求打印 t, p, d_bar, se, df
    print(
        f"{name:9s} | "
        f"t = {t: .5f}, "
        f"p = {p: .5f}, "
        f"d_bar = {d_bar: .5f}, "
        f"se = {se: .5f}, "
        f"df = {df}"
    )






