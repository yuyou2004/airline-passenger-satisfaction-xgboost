# 基于 XGBoost 的航空乘客满意度预测系统设计与实现

基于 Flask + MySQL 的航空乘客满意度预测与可视化分析系统。系统使用逻辑回归、随机森林、XGBoost 和 SVM 对乘客满意度进行建模与对比，支持数据探索、模型训练、单条/批量预测、SHAP 可解释性分析和后台管理。

![系统 ER 图](航空乘客满意度预测系统ER图_高清版.png)

## 功能概览

- 用户注册、登录、个人中心、历史记录和反馈提交
- 管理员数据探索：CSV 上传、缺失值查看与处理、数据统计
- 模型训练与对比：逻辑回归、随机森林、XGBoost、SVM
- XGBoost 超参数调优、特征重要性分析和模型导出
- 单条乘客满意度预测与 CSV 批量预测
- SHAP 特征贡献分析
- 管理员用户管理、模型管理、反馈管理和训练历史查看

## 技术栈

| 类别 | 技术 |
| --- | --- |
| 后端 | Python 3.10、Flask |
| 数据库 | MySQL（PyMySQL） |
| 机器学习 | scikit-learn、XGBoost、SHAP |
| 数据处理 | pandas、NumPy、joblib |
| 可视化 | Matplotlib、Seaborn、Chart.js |
| 前端 | HTML、CSS、JavaScript、Jinja2 模板、Font Awesome |

## 模型评估结果

以下结果记录在 [`model/model_metrics.csv`](model/model_metrics.csv)：

| 模型 | 准确率 | AUC | F1-Score | 召回率 |
| --- | ---: | ---: | ---: | ---: |
| 逻辑回归 | 0.8695 | 0.9290 | 0.8516 | 0.8635 |
| 随机森林 | 0.9347 | 0.9862 | 0.9250 | 0.9293 |
| XGBoost（基础） | 0.9623 | 0.9950 | 0.9562 | 0.9514 |
| SVM | 0.9527 | 0.9879 | 0.9455 | 0.9456 |

> 结果来自项目训练记录，重新训练后可能略有变化。

## 项目结构

```text
.
├── app.py                    # Flask 应用入口
├── config.py                 # 环境变量配置读取
├── .env.example              # 环境变量模板
├── requirements.txt          # Python 依赖
├── model_train.py            # 主训练脚本
├── data_process.py           # 数据清洗与特征工程
├── mysql_db.py               # 数据库初始化
├── init_admin.py             # 管理员账号初始化
├── model/                    # 训练好的模型、预处理器和评估结果
├── data/                     # 训练集、测试集及处理后的数据
├── templates/                # Flask HTML 模板
├── static/                   # CSS 与图片资源
├── temp/                     # 批量预测结果
├── upload_train_data/        # 上传训练数据的快照
├── eda_plots/                # 探索性分析图
├── eda_plots_3_1/            # 论文 3.1 节图表
├── chapter4_plots/           # 第 4 章模型对比图
├── chapter4_plots_paper/     # 第 4 章论文版图表
├── feature_plots/            # 特征重要性图表
├── shap_aligned_plots/       # 对齐版 SHAP 图
└── shap_final_result/        # 最终 SHAP 图
```

## 快速开始

### 1. 准备环境

- Python 3.10+
- MySQL 8.x（需要能够创建数据库和表）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 配置环境变量

仓库不包含 `.env`。复制模板并填写真实配置：

```powershell
Copy-Item .env.example .env
```

[`config.py`](config.py) 会读取项目根目录的 `.env`：

| 变量 | 说明 |
| --- | --- |
| `FLASK_SECRET_KEY` | Flask session 签名密钥 |
| `MYSQL_HOST` | MySQL 主机，默认 `localhost` |
| `MYSQL_PORT` | MySQL 端口，默认 `3306` |
| `MYSQL_USER` | MySQL 用户名 |
| `MYSQL_PASSWORD` | MySQL 密码 |
| `MYSQL_DB` | 数据库名，默认 `airline_satisfaction` |
| `ADMIN_USERNAME` | 初始化管理员用户名 |
| `ADMIN_PASSWORD` | 初始化管理员密码 |

不要将 `.env` 提交到 Git。`.gitignore` 已排除该文件。

### 3. 初始化数据库

```powershell
python mysql_db.py
python init_admin.py
```

- `mysql_db.py` 会创建 `airline_satisfaction` 数据库和 13 张业务表，并填充演示数据。
- `init_admin.py` 会使用 `ADMIN_USERNAME` 和 `ADMIN_PASSWORD` 创建管理员账号（账号已存在时不会重复创建）。
- 脚本中包含演示账号数据；正式部署前请移除或替换默认演示账号。

### 4. 启动系统

```powershell
python app.py
```

启动后访问：

```text
http://127.0.0.1:5000
```

`app.py` 默认监听 `0.0.0.0:5000`。如果只在本机演示，建议改成 `127.0.0.1`，不要直接暴露到公网。

> Windows PowerShell 如果出现中文或 emoji 输出编码错误，可以先执行：
> `$env:PYTHONIOENCODING='utf-8'`。

## 文件与目录说明

### 应用与配置

| 文件 | 说明 |
| --- | --- |
| [`app.py`](app.py) | Flask 主应用，包含登录注册、管理员权限、数据探索、模型训练、预测、历史记录和反馈等路由 |
| [`config.py`](config.py) | 从 `.env` / 环境变量读取 Flask、MySQL 和管理员配置，缺失必需变量时启动报错 |
| [`.env.example`](.env.example) | 环境变量示例，不包含真实密码 |
| [`.gitignore`](.gitignore) | 忽略 `.env`、虚拟环境和 Python 缓存 |
| [`requirements.txt`](requirements.txt) | 项目依赖及测试过的版本 |
| [`baomin.py`](baomin.py) | 旧版本 Flask 应用备份，保留作历史参考，当前入口以 `app.py` 为准 |
| [`1111.py`](1111.py) | 空文件，占位 |
| [`baomin2.model.py`](baomin2.model.py) | 空文件，占位 |
| [`requirements,txt`](requirements,txt) | 空的旧文件（文件名有误）；请使用 `requirements.txt` |

### 数据库相关

| 文件 | 说明 |
| --- | --- |
| [`mysql_db.py`](mysql_db.py) | 创建数据库、13 张业务表并写入演示数据 |
| [`init_admin.py`](init_admin.py) | 按环境变量创建管理员账号 |
| [`check_mysql_tables.py`](check_mysql_tables.py) | 查询数据库表信息并生成表统计图和明细 |
| `mysql_*_tables_stats.csv` | 数据库表数据统计导出 |
| `mysql_*_tables_visualization.png` | 数据库表数据可视化结果 |

### 数据处理、训练与分析

| 文件 | 说明 |
| --- | --- |
| [`data_process.py`](data_process.py) | 数据加载、清洗、特征工程、探索性分析和训练/测试数据划分 |
| [`model_train.py`](model_train.py) | 主训练脚本：预处理、四模型训练、XGBoost 调优、指标计算与模型保存 |
| [`baomin_model.py`](baomin_model.py) | 旧版模型训练与对比流程，保留作参考 |
| [`train.py`](train.py) | 早期基线与多模型训练脚本，结果保存到项目根目录 |
| [`save_model.py`](save_model.py) | 简易 XGBoost 训练和序列化脚本 |
| [`fix_preprocessor.py`](fix_preprocessor.py) | 重新生成/修复预处理器的辅助脚本，内含本机绝对路径 |
| [`check_model_features.py`](check_model_features.py) | 查看 XGBoost 模型训练时使用的特征顺序 |
| [`convert_model.py`](convert_model.py) | 将 `best_xgb_model.pkl` 转换为 `best_xgb_model.json` |
| [`feature_importance_analysis.py`](feature_importance_analysis.py) | 模型特征重要性分析 |
| [`shap_only.py`](shap_only.py) | 独立运行 SHAP 分析并输出图表 |
| [`图4-3_XGBoost网格搜索迭代曲线.py`](图4-3_XGBoost网格搜索迭代曲线.py) | XGBoost 网格搜索与迭代曲线绘制 |
| [`模型图.py`](模型图.py) | 绘制模型性能雷达图、ROC 曲线、调参曲线和特征重要性图 |
| [`数据预处理流程图.py`](数据预处理流程图.py) | 绘制缺失值、相关性等数据预处理过程图，内含本机绝对路径 |
| [`er.py`](er.py) | 绘制系统 ER 图 |

### 测试与实验脚本

| 文件 | 说明 |
| --- | --- |
| [`test.py`](test.py) | 加载本机绝对路径的 XGBoost 模型做预测验证 |
| [`test_model.py`](test_model.py) | 统计训练数据中“全 1 分”样本的满意度分布 |
| [`test_single_prediction.py`](test_single_prediction.py) | 单条样本预处理与预测测试 |
| [`test biaoqian.py`](test%20biaoqian.py) | 自动识别满意度标签列并做基础预处理试验 |
| [`test轰炸.py`](test轰炸.py) | 对本地 `/predict` 发送若干次请求的连通性测试脚本 |

### 数据、模型和图表产物

| 文件 | 说明 |
| --- | --- |
| `lr_model.pkl`、`rf_model.pkl`、`svm_model.pkl`、`xgb_model.pkl` | `train.py` 阶段生成的旧版模型文件；当前 Flask 应用主要使用 `model/` 下的模型 |
| `scaler.pkl` | 旧版标准化器 |
| `train_processed.csv`、`test_processed.csv` | 处理后的完整训练/测试数据 |
| `feature_names.txt`、`全部特征列表.txt` | 模型特征名称清单 |
| `全量特征重要性.csv`、`全量特征重要性_修正版.csv` | 特征重要性分析结果 |
| `train_correlation_heatmap.png`、`train_feature_variance.png`、`train_missing_values.png` | 训练数据相关性、方差和缺失值图表 |
| `mysql_10_tables_stats.csv`、`mysql_10_tables_visualization.png` | 10 张表版本的统计导出与可视化 |
| `mysql_12_tables_stats.csv`、`mysql_12_tables_visualization.png` | 12 张表版本的统计导出与可视化 |
| `mysql_tables_stats.csv`、`mysql_tables_visualization.png` | 早期数据库表统计与可视化 |
| `航空乘客满意度预测系统ER图.png`、`航空乘客满意度预测系统ER图_高清版.png` | 系统 ER 图 |
| `图4-3_XGBoost网格搜索迭代曲线.png` | XGBoost 网格搜索迭代曲线结果 |

### 子目录

| 目录 | 说明 |
| --- | --- |
| `templates/` | 17 个 Flask HTML 页面，覆盖登录注册、首页、预测、批量预测、历史记录、反馈、个人中心以及管理员端页面 |
| `static/` | 页面静态资源：`css/style.css`、背景图、飞机图和站点图标 |
| `data/` | 原始训练集/测试集，以及编码后的 `X_train.csv`、`X_test.csv`、`y_train.csv`、`y_test.csv`、SVM 版本和中间处理数据 |
| `model/` | 训练好的模型、预处理器、缺失值填充器、标准化器、标签编码器、特征列表、评估指标和特征重要性结果 |
| `temp/` | 批量预测生成的预测结果 CSV |
| `upload_train_data/` | 页面上传训练数据时保存的历史副本 |
| `eda_plots/` | 基础探索性分析图（类别满意度、相关热力图、飞行距离分布等） |
| `eda_plots_3_1/` | 论文 3.1 节使用的 5 张探索性分析图 |
| `chapter4_plots/` | 第 4 章模型对比与特征重要性图 |
| `chapter4_plots_paper/` | 论文第 4 章使用的 4 张图，含 XGBoost 调参曲线 |
| `feature_plots/` | 特征重要性明细 CSV 和 Top15 图 |
| `shap_aligned_plots/` | 对齐后的 SHAP beeswarm 图与 force 图 |
| `shap_final_result/` | 最终版 SHAP 图，包括 beeswarm、force、waterfall 和 dot 图 |

`model/` 中较关键的文件：

- `best_xgb_model.pkl` / `best_xgb_model.json`：最优 XGBoost 模型
- `logistic_regression_model.pkl`、`random_forest_model.pkl`、`svm_model.pkl`、`xgboost_model.pkl`：对比模型
- `preprocessor.pkl`、`simple_imputer.pkl`、`standard_scaler.pkl`、`svm_scaler.pkl`、`label_encoder.pkl`、`predict_utils.pkl`：预处理组件
- `train_features.json`、`fixed_feature_names.json`、`train_stats.json`：特征与统计信息
- `model_metrics.csv`、`xgb_best_params.csv`：评估指标与调参结果
- `feature_importance.csv`、`full_feature_importance.csv`、`xgb_feature_importance.csv`：特征重要性结果

## 数据说明

- `data/train.csv`：103,904 行 × 25 列，包含乘客属性、服务评分、延误时间和满意度标签。
- `data/test.csv`：25,976 行 × 25 列，字段结构与训练集一致。
- 仓库中还包含处理后的数据、模型和图表中间产物，便于复现实验和查看结果。
- 数据集的具体来源和再分发许可请以实际获取渠道为准；公开或商用前请确认原数据集的授权条款。

## 已知限制与部署提示

- 该项目为课程/演示性质，未做生产级安全加固。
- 当前登录逻辑兼容历史明文密码数据；正式部署前建议统一改为哈希存储，并移除调试日志中的敏感输出。
- `mysql_db.py`、`test.py`、`fix_preprocessor.py` 和 `数据预处理流程图.py` 中仍保留了本机绝对路径或演示数据，跨机器运行前需要按实际情况调整。
- `app.py` 使用 Flask 开发服务器，生产环境请使用 WSGI 服务器，并限制数据库监听地址、使用最小权限数据库账号。
- 仓库中没有提交 `.env`；克隆后必须自行创建并填写。
