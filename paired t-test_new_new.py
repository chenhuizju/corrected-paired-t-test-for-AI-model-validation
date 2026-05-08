import os
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

# =============== 1) Excel 路径 ===============
xlsx_path = r"C:\Users\qch19\Pin_array_optimization\paired_t_test_input.xlsx"

if not os.path.exists(xlsx_path):
    raise FileNotFoundError(f"File not found: {xlsx_path}")

# =============== 2) 读取 E~I 列（Recall~AUPRC） ===============
df = pd.read_excel(xlsx_path, sheet_name=0, usecols="E:I", header=None, engine="openpyxl")

proposed_block = df.iloc[1:6, :]   # 行 2-6，列 E-I
resnet_block  = df.iloc[6:11, :]   # 行 7-11，列 E-I

proposed_block = proposed_block.to_numpy(dtype=float)
resnet_block   = resnet_block.to_numpy(dtype=float)

# =============== 3) 分配到各个变量 ===============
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

# =============== (新增) 计算 paired Cohen's d (dz) ===============
def cohen_d_paired(a, b, eps=1e-12):
    """
    Paired Cohen's d (a.k.a. Cohen's dz):
      dz = mean(a - b) / std(a - b, ddof=1)
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    sd = diff.std(ddof=1)
    if sd < eps:  # 避免除以 0
        return np.inf if diff.mean() > 0 else (-np.inf if diff.mean() < 0 else 0.0)
    return diff.mean() / sd

# =============== 4) 统一做 paired t-test 并输出 ===============
alternative = "two-sided"  # 'two-sided' | 'greater' | 'less'

metrics = [
    ("Recall",    proposed_recall,    resnet50_recall),
    ("Precision", proposed_precision, resnet50_precision),
    ("F1score",   proposed_f1score,   resnet50_f1score),
    ("Accuracy",  proposed_accuracy,  resnet50_accuracy),
    ("AUPRC",     proposed_auprc,     resnet50_auprc),
]

for name, a, b in metrics:
    t, p = ttest_rel(a, b, alternative=alternative)

    d = cohen_d_paired(a, b)

    print(f"{name}: t = {t:.5f}, p = {p:.5f}, Cohen's d(z) = {d:.5f}")










