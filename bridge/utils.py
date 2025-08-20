import numpy as np
import pandas as pd
import ast
import re
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from nltk.tokenize import RegexpTokenizer
from typing import Tuple, Optional, List

def Find(item, lst):
    """
    Returns the index of 'item' in 'lst' if and only if it appears exactly once.
    Raises ValueError if the item is not found or if there are multiple matches.
    """
    idxs = [i for i, x in enumerate(lst) if x == item]
    if len(idxs) == 0:
        raise ValueError(f"Item {item!r} not found in the list.")
    elif len(idxs) > 1:
        raise ValueError(f"Item {item!r} found multiple times in the list.")
    return idxs[0]
  
def PlotCalibrationCurves(y_true, y_probs, n_bins=10, strategy='quantile'):
    """
    Plot probability calibration curves for each class in a multiclass classification setting.

    Args:
        y_true (array-like): True labels (integer encoded, values 0 to K-1).
        y_probs (array-like): Predicted probabilities for each class (shape: n_samples x K).
        n_bins (int, optional): Number of bins to compute calibration curve (default: 10).
        strategy (str, optional): Binning strategy for calibration_curve ('uniform' or 'quantile').
    
    Displays:
        A matplotlib plot with one calibration curve per class, and a "perfectly calibrated" reference line.
    """
    K = y_probs.shape[1]
    plt.figure(figsize=(4, 3))

    for k in range(K):
        prob_true, prob_pred = calibration_curve((y_true == k).astype(int), y_probs[:, k], n_bins=n_bins, strategy=strategy)
        plt.plot(prob_pred, prob_true, marker='o', label=f'Class {k}')
    
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.legend()
    plt.grid()
    plt.show()

def Logit(x, eps=1e-10):
    """
    Numerically-stable logit function.

    Args:
        x (float or np.ndarray): Probability value(s), must be in [0, 1].
        eps (float): Small value added for numerical stability.

    Returns:
        float or np.ndarray: Logit-transformed value(s).
    """
    return np.log((x + eps) / (1 - x + eps))

def ExtractTextsFeatures(texts):
    """
    Extracts structural and stylistic features from a list of markdown texts.

    Args:
        texts (list of str): List of markdown strings.

    Returns:
        pd.DataFrame: DataFrame of extracted features (one row per text).
    """
    feats = np.array([ExtractTextFeatures(text, list=True) for text in texts])
    feats = pd.DataFrame(feats, columns=list(ExtractTextFeatures(texts[0], list=False).keys()))
    return feats
    
def ExtractTextFeatures(text, list=True):
    """
    Extracts various text features from a markdown string.

    Features include:
        - header_count: Number of markdown headers (#, ##, etc.)
        - bold_word_count: Number of words in bold
        - italic_word_count: Number of words in italics
        - list_count: Number of list items (bullet or ordered)

    Args:
        text (str): Markdown or plain text.
        list (bool, optional): If True, returns feature values as a list. If False, returns as a dict.

    Returns:
        list or dict: Extracted feature values, as list (default) or dictionary (if list=False).
    """
    # Markdown header count (lines starting with '#')
    header_count = sum(1 for line in text.splitlines() if line.lstrip().startswith('#'))
    
    # Bold word count (**bold** or __bold__)
    bold_matches = re.findall(r'(\*\*|__)(.*?)\1', text)
    bold_word_count = sum(len(content.split()) for marker, content in bold_matches)
    
    # Italic word count (*italic* or _italic_, but not bold)
    italic_matches_asterisk = re.findall(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)', text)
    italic_matches_underscore = re.findall(r'(?<!_)_(?!_)(.+?)(?<!_)_(?!_)', text)
    italic_word_count = sum(len(match.split()) for match in (italic_matches_asterisk + italic_matches_underscore))
    
    # List count (lines that start with '-', '*', '+', or ordered lists like "1. ")
    list_pattern = re.compile(r'^\s*(?:[-*+]\s+|\d+\.\s+)', re.MULTILINE)
    list_count = len(list_pattern.findall(text))

    features = {
        'header_count': header_count,
        'bold_word_count': bold_word_count,
        'italic_word_count': italic_word_count,
        'list_count': list_count,
    }
    if list:
        return [v for v in features.values()]
    else:
        return features

def LatexTable(estimates: np.ndarray,
                pvalues: np.ndarray,
                row_labels: list,
                col_labels: list,
                caption: str = "Regression Estimates with Significance",
                label: str = "tab:estimates") -> str:
    r"""
    Generates LaTeX code for a publication-quality table using booktabs, siunitx, and row coloring.

    Preamble requirements (add these to your document preamble):
      \usepackage{booktabs,siunitx,xcolor,colortbl}
      \renewcommand{\arraystretch}{1.2}

    Parameters:
    - estimates: 2D numpy array of estimate values.
    - pvalues:   2D numpy array of p-values (same shape as estimates).
    - row_labels:list of row names.
    - col_labels:list of column names.
    - caption:   Table caption.
    - label:     Table label for referencing.

    Returns:
    - A string containing the full LaTeX table code.
    """
    nrows, ncols = estimates.shape
    # Build siunitx column spec: one 'l' + S[table-format=2.2] per column
    col_spec = "l" + "".join(["S[table-format=2.2]"] * ncols)

    lines = []
    # Table float environment
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(fr"\caption{{{caption}}}")
    lines.append(fr"\label{{{label}}}")
    # Alternate row coloring
    lines.append(r"\rowcolors{2}{white}{gray!10}")
    # Begin tabular with booktabs
    lines.append(r"\resizebox{\textwidth}{!}{")
    lines.append(fr"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    # Header row
    header = " & ".join([""] + [f"{{{h}}}" for h in col_labels]) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    # Data rows
    for i, row_name in enumerate(row_labels):
        entries = []
        for j in range(ncols):
            est = estimates[i, j]
            p = pvalues[i, j]
            val = f"{est:.2f}"
            # Formatting and stars
            if p < 0.01:
                formatted = rf"\textbf{{{val}***}}"
            elif p < 0.05:
                formatted = rf"\textbf{{{val}**}}"
            elif p < 0.1:
                formatted = rf"\textbf{{{val}*}}"
            else:
                formatted = val
            entries.append(formatted)
        line = " & ".join([row_name] + entries) + r" \\"
        lines.append(line)

    lines.append(r"\bottomrule")
    total_cols = ncols + 1
    legend = (r"\multicolumn{" + str(total_cols) +
              r"}{l}{\footnotesize Significance: "
              r"\textbf{\textit{***}} $p<0.01$, "
              r"\textbf{**} $p<0.05$, "
              r"\textit{*} $p<0.10$.} \\")
    lines.append(legend)
    lines.append(r"\end{tabular}")
    lines.append(r"}")
    # Legend below table
    lines.append(r"\end{table}")

    return "\n".join(lines)
    
def CalibrationCurves(y_true, y_probs, n_bins=10, strategy='quantile'):
    """
    Plots K probability calibration curves, one for each class.

    Parameters:
    - y_true: array-like, shape (n_samples,)
        True labels (integer encoded, 0 to K-1).
    - y_probs: array-like, shape (n_samples, K)
        Predicted probabilities for each class.
    - n_bins: int, optional (default=10)
        Number of bins used to compute the calibration curve.
    """
    K = y_probs.shape[1]
    probs_true, probs_pred = [], []
    for k in range(K):
        prob_true, prob_pred = calibration_curve((y_true == k).astype(int), y_probs[:, k], n_bins=n_bins, strategy=strategy)
        probs_true.append(prob_true)
        probs_pred.append(prob_pred)
        
    error = np.mean([np.abs(a-b).mean() for a,b in zip(prob_true, prob_pred)])
    return error, probs_true, probs_pred

def ComputeMetrics(P,Y,K):
    acc=float((P.squeeze().reshape(-1,K+1).argmax(-1)==Y).mean())
    loss=float(np.mean([-np.log(P.squeeze().reshape(-1,K+1)[i,y]) for i,y in enumerate(Y)]))
    calib=CalibrationCurves(Y, P.squeeze().reshape(-1,K+1))[0]
    return acc, loss, calib

def PlotByMethod(
    df: pd.DataFrame,
    col: str,
    ylabel: str,
    ylim: Tuple[Optional[float], Optional[float]] = (None, None),
    judge_order=None,
    method_order: Optional[List[str]] = None,
    *,
    break_ylim: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    break_hspace: float = 0.05,
    figsize: Tuple[int, int] = (8, 6),
    label_fontsize: int = 12,
    tick_fontsize: int = 10,
    legend_fontsize: int = 10,
    legend: bool = False,
    xticklabels: bool = False,
    ax: Optional[plt.Axes] = None,
):
    """
    Grouped bar-plot (mean ± 1 SD) of *col* across *judge* / *method*.
    """

    # --- 1. Ensure 'judge' is categorical with desired order ---
    if judge_order is not None:
        df = df.copy()
        df['judge'] = pd.Categorical(df['judge'], categories=judge_order, ordered=True)

    # --- 2. Aggregate ---
    summary = (
        df.groupby(['judge', 'method'])[col]
          .agg(['mean', 'std'])
          .reset_index()
    )

    # --- 3. Enforce 'judge' and 'method' order in summary ---
    if judge_order is not None:
        summary['judge'] = pd.Categorical(summary['judge'], categories=judge_order, ordered=True)
    else:
        judge_order = summary['judge'].unique().tolist()

    if method_order is None:
        method_order = summary['method'].unique().tolist()
    summary['method'] = pd.Categorical(summary['method'], categories=method_order, ordered=True)

    # --- 4. Sort summary by judge and method for consistent plotting ---
    summary = summary.sort_values(['judge', 'method'])

    # --- DEBUGGING: Print for order issues ---
    print('\n[DEBUG] judge_order:', judge_order)
    print('[DEBUG] unique judges in summary:', summary["judge"].unique())
    print('[DEBUG] method_order:', method_order)
    print('[DEBUG] unique methods in summary:', summary["method"].unique())

    # --- 5. Axes setup ---
    owns_fig = False
    if break_ylim is not None:
        from brokenaxes import brokenaxes
        fig = plt.figure(figsize=figsize)
        bax = brokenaxes(ylims=break_ylim, hspace=break_hspace)
        ax_obj = bax
        owns_fig = True
    else:
        if ax is None:
            fig, ax_obj = plt.subplots(figsize=figsize)
            owns_fig = True
        else:
            ax_obj = ax

    judges  = judge_order
    methods = method_order
    x       = np.arange(len(judges))
    width   = 0.8 / len(methods)

    # --- 6. Draw bars ---
    for i, method in enumerate(methods):
        rows = summary[summary['method'] == method]
        # Make sure all judges are present; fill missing with NaN
        means = rows.set_index('judge').reindex(judges)['mean']
        stds = rows.set_index('judge').reindex(judges)['std']
        offset = (i - (len(methods) - 1) / 2) * width
        ax_obj.bar(
            x + offset,
            means.values,
            width=width,
            yerr=stds.values,
            capsize=4,
            label=str(method)
        )

    # --- 7. Formatting ---
    if xticklabels:
        ax_obj.set_xticks(
            x,
            labels=judges,
            ha='center',
            fontsize=tick_fontsize,
        )
    else:
        ax_obj.set_xticks(x, labels=[''] * len(judges))

    ax_obj.set_ylabel(ylabel, fontsize=label_fontsize)

    if break_ylim is None and any(v is not None for v in ylim):
        ax_obj.set_ylim(ylim)

    ax_obj.tick_params(axis='both', labelsize=tick_fontsize)
    ax_obj.grid(alpha=0.2)

    if legend:
        ax_obj.legend(fontsize=legend_fontsize, title_fontsize=legend_fontsize)

    # --- 8. Return ---
    if owns_fig:
        fig.tight_layout()
        return fig, ax_obj
    else:
        return ax_obj
