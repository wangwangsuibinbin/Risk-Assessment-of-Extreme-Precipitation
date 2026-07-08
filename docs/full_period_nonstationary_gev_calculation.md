# 1985-2100 连续非平稳 GEV 计算说明

## 1. 目标

本流程用于计算全球低压和中压电力基础设施的极端降水筛查指标。每个 GCM 和每个 SSP 单独拟合一套 1985-2100 连续非平稳 GEV 模型。历史参考值从同一套连续拟合中提取，未来变化按三个 25 年窗口统计。

主要输出包括：

- RPEI：return-period erosion index，表示参考设计事件的等效重现期缩短程度。
- CAPF：climate-adjusted precipitation factor，表示同一设计重现期下未来降水相对参考降水的比例。
- P25/P50/P75 空间图、网格点分布图、年度轨迹图、阈值曲线和空间规划复核分级图。

## 2. 输入数据和年份

原始逐日降水 NetCDF 位于：

```text
D:/QQ/PhD/cmip6_split/<MODEL>/
```

使用的 5 个 GCM 为：

```text
ACCESS-CM2
ACCESS-ESM1-5
MPI-ESM1-2-HR
MRI-ESM2-0
NorESM2-MM
```

使用的情景为 SSP1-2.6、SSP2-4.5、SSP3-7.0 和 SSP5-8.5。`prepare_full_period_rx1d.py` 读取变量 `pr`，将 kg m-2 s-1 乘以 86400 转为 mm/day，并对每个年度文件提取全年最大日降水 Rx1d。已存在的 Rx1d 文件会跳过。

| 数据段 | 年份 | 年数 |
| --- | --- | ---: |
| historical | 1985-2014 | 30 |
| SSP scenario | 2015-2100 | 86 |
| 连续拟合样本 | 1985-2100 | 116 |

代码会检查每个模型、情景和年份是否齐全。缺少年份时会停止并报告缺失文件。

## 3. 非平稳 GEV 模型

对每个网格点，将年份标准化为：

```text
c = (year - mean(year)) / std(year)
```

GEV 参数化为：

```text
mu(c) = beta0 + beta1 * c
log(sigma(c)) = alpha0 + alpha1 * c
xi(c) = xi
```

其中位置参数和尺度参数随年份线性变化，形状参数保持常数。参数使用最大似然和 L-BFGS-B 有界优化估计。初始位置为样本均值，初始尺度为样本标准差，两个斜率初值为 0，形状参数初值为 0。log-scale slope 限定在 -2 到 2，shape 限定在 -0.5 到 0.5，scale 和 GEV support 条件在似然计算中检查。

每个模型-情景会输出诊断 CSV，记录拟合状态、样本量、目标函数值、参数边界命中次数和有效格点比例。

## 4. 1985-2025 参考值

参考期为 1985-2025，共 41 年。它不是单独的平稳历史拟合，而是在每个 GCM-SSP 的 1985-2100 连续非平稳拟合中逐年计算参考设计重现期降水，再取 1985-2025 的时间中位数。

因此，每个 SSP 都有自己的 near-current reference 栅格。这样做的目的，是让参考值和未来值来自同一套连续非平稳模型。

## 5. 未来窗口和 P25/P50/P75

未来窗口为：

| 标签 | 年份 | 年数 |
| --- | --- | ---: |
| 2026_2050 | 2026-2050 | 25 |
| 2051_2075 | 2051-2075 | 25 |
| 2076_2100 | 2076-2100 | 25 |

每个网格点在每个未来窗口内逐年计算：

- 同一设计重现期下的未来降水；
- 参考设计降水在未来年份中的等效重现期。

然后对 25 个年度值取 P25、P50 和 P75。这些分位数表示窗口内部的年度变化，不是统计置信区间。

RPEI 的方向与等效重现期相反，因为等效重现期越小，侵蚀越强。因此 RPEI 输出分位数使用以下映射：

| RPEI 输出 | 使用的等效重现期分位数 |
| --- | --- |
| P25 | P75 |
| P50 | P50 |
| P75 | P25 |

CAPF 越大表示降水增幅越强，因此 CAPF 直接使用同名降水分位数。

## 6. RPEI 和 CAPF

CAPF 计算为：

```text
CAPF = z_future(T_design) / z_reference(T_design)
```

RPEI 计算为：

```text
RPEI = (design_return_period - future_equivalent_return_period) / design_return_period
```

阈值设置为：

```text
RPEI >= 0.25
CAPF > 1.2
```

阈值曲线和汇总表使用有效基础设施长度加权。阈值敏感性表同时计算 RPEI = 0.20/0.25/0.30 和 CAPF = 1.10/1.20/1.30。

## 7. 集合和空间统计顺序

主要聚合顺序为：

```text
annual fitted value
-> 25-year temporal P25/P50/P75 for each GCM
-> five-GCM ensemble median or model range
-> spatial summary or infrastructure-length exceedance ratio
```

空间地图使用五个 GCM 的集合中位数。Table 3 使用五个 GCM 的模型范围。小提琴图使用有效基础设施网格点的未加权分布，并叠加空间 P25/P50/P75。

年度时间序列使用五个 GCM 集合中位数网格的空间 P50 曲线，阴影表示有效基础设施网格之间的空间 P25-P75。年度阈值曲线使用有效基础设施长度加权。

## 8. 空间规划复核分级

规划复核分级使用 ensemble-median P50 的 RPEI 和 CAPF，对每个有效基础设施网格点分类：

| 类别 | 条件 | 含义 |
| --- | --- | --- |
| Monitor and review | RPEI < 0.25 且 CAPF <= 1.2 | 常规监测，并在资产更新前复核本地资料 |
| Local assessment recommended | RPEI >= 0.25 或 CAPF > 1.2 | 复核本地设计降雨、排水能力、资产高程、防水和路径冗余 |
| Priority local assessment | RPEI >= 0.25 且 CAPF > 1.2 | 优先开展场址级水文复核、排水能力检查、资产高程核查；是否采用适应方案仍需本地工程和成本效益证据 |

该分级用于确定复核顺序。实际工程措施仍需结合本地设计标准、场址水文、资产状态、关键性和成本效益分析。

## 9. 主要输出文件

主要结果写入：

```text
cmip6/revision_full_period_nonstationary/
```

常用文件包括：

| 内容 | 示例 |
| --- | --- |
| 参数栅格 | `results_for_gev/by_model/<MODEL>/nonstationary_params_ssp245_<MODEL>.tif` |
| 参考降水 | `results_for_gev/by_model/<MODEL>/historical_ref_ssp245_1985_2025_<MODEL>.tif` |
| 未来降水 | `results_for_gev/by_model/<MODEL>/ssp245_pre_2026_2050_p50_<MODEL>.tif` |
| 等效重现期 | `results_for_gev/by_model/<MODEL>/newRT_under_ssp245_2026_2050_p50_<MODEL>.tif` |
| RPEI | `results_for_rpei/f_normal/MV_under_ssp245_2026_2050_p50_<MODEL>.tif` |
| CAPF | `results_for_capf/f_normal/MV_under_ssp245_2026_2050_p50_<MODEL>.tif` |
| 年度空间统计 | `plot_data/annual_spatial_summary.csv` |
| 年度分布热图数据 | `plot_data/annual_distribution_heatmap.csv` |
| 阈值敏感性 | `tables/threshold_sensitivity.csv` |
| 规划复核分级表 | `tables/construction_recommendations.csv` |
| 论文图件 | `figures_manuscript/` |

## 10. 复现命令

在 `cmip6` 目录运行：

```bat
run_full_period_nonstationary.cmd
```

脚本依次执行：

1. 生成缺失 Rx1d；
2. 拟合连续非平稳 GEV；
3. 派生 RPEI 和 CAPF；
4. 汇总模型范围；
5. 生成年度绘图数据；
6. 生成阈值敏感性表；
7. 生成空间规划复核分级；
8. 输出论文图件。

如果中途停止，已存在的中间文件会被复用，可以重新运行同一命令继续。
