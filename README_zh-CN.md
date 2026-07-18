# DCTS-TCN 公开代码说明

本项目提供水供管道维修后剩余使用寿命预测的完整代码，包括公共数据下载、按预测时点构建无未来信息泄漏的复发事件队列、DCTS-TCN 训练、删失感知评估、对比模型、Bootstrap 不确定性分析和绘图。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .
```

## 先运行合成数据示例

```bash
python examples/make_synthetic_data.py --output data/raw/synthetic_breaks.csv
python scripts/prepare_data.py \
  --input-csv data/raw/synthetic_breaks.csv \
  --output-dir data/processed_synthetic
python scripts/train_model.py \
  --cohort-dir data/processed_synthetic \
  --output-dir outputs/synthetic \
  --skip-bootstrap
python scripts/make_figures.py \
  --cohort-dir data/processed_synthetic \
  --run-dir outputs/synthetic \
  --output-dir outputs/synthetic_figures
```

## 公共数据完整流程

```bash
python scripts/download_data.py --output data/raw/water_main_breaks.csv
python scripts/prepare_data.py \
  --input-csv data/raw/water_main_breaks.csv \
  --output-dir data/processed
python scripts/train_model.py \
  --cohort-dir data/processed \
  --output-dir outputs/dcts_tcn
python scripts/train_baselines.py \
  --cohort-dir data/processed \
  --output-dir outputs/baselines
python scripts/make_figures.py \
  --cohort-dir data/processed \
  --run-dir outputs/dcts_tcn \
  --output-dir outputs/figures
```

默认设置采用 32 个季度的八年历史、12 个动态通道、四层因果膨胀 TCN、资产特异性正退化速度、四分量 Weibull 混合分布和右删失负对数似然。时间划分为：2012 年及以前训练，2013–2016 年验证，2017–2022 年测试；数据关闭日期为 2022-10-28。

详细的数据字段、模型公式、指标定义、输出文件和版本管理说明见英文版 `README.md`。

## 注意

公共市政图层会持续更新。默认流程会按研究关闭日期过滤，但当前下载的数据仍可能与留存的历史清洗快照存在字段修订差异。需要固定结果时，请保存原始 CSV、校验和、配置文件和运行环境。

软件采用 MIT License；原始数据遵循数据提供方条款。
