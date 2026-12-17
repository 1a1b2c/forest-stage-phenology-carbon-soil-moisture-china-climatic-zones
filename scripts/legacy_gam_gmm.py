# -*- coding: utf-8 -*-
"""GAM and GMM distribution-fitting helpers.

Function definitions copied unchanged from the original GMM-GAM comparison
script used for the subtropical-zone consistency check (s48); the top-level
driver of that script is not included.
"""
import warnings

import numpy as np
from pygam import GAM, s
from scipy.integrate import trapezoid
from scipy.signal import find_peaks
from sklearn.mixture import GaussianMixture

warnings.filterwarnings('ignore')

# ==================== GAM方法函数 ====================
def extract_phenology_metrics_gam(stage_data, x_smooth, y_smooth):
    """
    从GAM拟合的平滑曲线中提取物候指标
    """
    peaks, properties = find_peaks(y_smooth, prominence=0.001)
    peaks = np.array(peaks, dtype=int)

    if len(peaks) == 0:
        peak_idx = np.argmax(y_smooth)
        peaks = np.array([peak_idx], dtype=int)

    peak_heights = y_smooth[peaks]
    sorted_indices = np.argsort(peak_heights)[::-1]
    sorted_peaks = peaks[sorted_indices]

    metrics = []

    for peak_idx in sorted_peaks[:3]:
        peak_value = x_smooth[peak_idx]
        peak_height = y_smooth[peak_idx]

        half_height = peak_height / 2

        left_idx = peak_idx
        while left_idx > 0 and y_smooth[left_idx] > half_height:
            left_idx -= 1

        right_idx = peak_idx
        while right_idx < len(y_smooth) - 1 and y_smooth[right_idx] > half_height:
            right_idx += 1

        fwhm = x_smooth[right_idx] - x_smooth[left_idx]
        std_dev = max(fwhm / 2.355, 0.01) if fwhm > 0 else 0.01

        total_area = trapezoid(y_smooth, x_smooth)
        peak_area = peak_height * std_dev * np.sqrt(2 * np.pi)
        weight = peak_area / total_area if total_area > 0 else 0

        metrics.append({
            'mean': float(peak_value),
            'std_dev': float(std_dev),
            'weight': float(min(weight, 1.0))
        })

    # 归一化权重
    total_weight = sum(m['weight'] for m in metrics)
    if total_weight > 0:
        for m in metrics:
            m['weight'] = m['weight'] / total_weight

    return metrics


def calculate_weighted_statistics(metrics):
    """
    计算加权平均值和加权标准差
    """
    weighted_mean = sum(m['mean'] * m['weight'] for m in metrics)

    variance_within = sum(m['std_dev'] ** 2 * m['weight'] for m in metrics)
    variance_between = sum(m['weight'] * (m['mean'] - weighted_mean) ** 2 for m in metrics)
    weighted_std_dev = np.sqrt(variance_within + variance_between)

    return weighted_mean, weighted_std_dev


def fit_gam(stage_data):
    """
    使用GAM方法拟合数据
    """
    bin_edges = np.arange(stage_data.min(), stage_data.max() + 0.5, 0.5)
    hist, edges = np.histogram(stage_data, bins=bin_edges, density=True)
    bin_centers = (edges[:-1] + edges[1:]) / 2

    X = bin_centers.reshape(-1, 1)
    y = hist

    best_gam = None
    best_aic = np.inf
    n_splines_range = [5, 10, 15, 20, 25]

    for n_splines in n_splines_range:
        try:
            gam = GAM(s(0, n_splines=n_splines, lam=0.6))
            gam.gridsearch(X, y, lam=np.logspace(-3, 3, 11))
            aic = gam.statistics_['AIC']

            if aic < best_aic:
                best_aic = aic
                best_gam = gam
        except:
            continue

    if best_gam is None:
        return None, None, None

    x_smooth = np.linspace(stage_data.min(), stage_data.max(), 1000)
    y_smooth = best_gam.predict(x_smooth.reshape(-1, 1))
    y_smooth = np.maximum(y_smooth, 0)

    metrics = extract_phenology_metrics_gam(stage_data, x_smooth, y_smooth)
    weighted_mean, weighted_std_dev = calculate_weighted_statistics(metrics)

    return metrics, weighted_mean, weighted_std_dev, best_aic


# ==================== GMM方法函数 ====================
def fit_gmm(stage_data):
    """
    使用GMM方法拟合数据
    """
    data_reshaped = stage_data.reshape(-1, 1)
    n_components_range = range(1, 4)

    aic_values = []
    bic_values = []
    gmm_models = []

    for n in n_components_range:
        gmm = GaussianMixture(n_components=n, random_state=42)
        gmm.fit(data_reshaped)
        aic_values.append(gmm.aic(data_reshaped))
        bic_values.append(gmm.bic(data_reshaped))
        gmm_models.append(gmm)

    best_n_aic = n_components_range[np.argmin(aic_values)]
    best_n_bic = n_components_range[np.argmin(bic_values)]
    best_gmm = gmm_models[np.argmin(aic_values)]

    # 提取参数
    metrics = []
    for i, (mean, covar) in enumerate(zip(best_gmm.means_, best_gmm.covariances_)):
        std_dev = np.sqrt(covar[0, 0])
        weight = best_gmm.weights_[i]
        metrics.append({
            'mean': float(mean[0]),
            'std_dev': float(std_dev),
            'weight': float(weight)
        })

    # 按权重排序
    metrics = sorted(metrics, key=lambda x: x['weight'], reverse=True)

    weighted_mean, weighted_std_dev = calculate_weighted_statistics(metrics)

    return metrics, weighted_mean, weighted_std_dev, min(aic_values), min(bic_values), best_n_aic, best_n_bic
