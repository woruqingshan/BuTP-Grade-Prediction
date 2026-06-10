# BuTP Grade Prediction

本项目用于基于学生课程成绩、课程能力权重和毕业去向数据，完成毕业去向预测，并在 Task3 中反推未修必修课需要达到的最低统一分数。

当前仓库重点支持 Task2 / Task3 的复现。Task1 用于重新生成课程能力权重，暂时不是默认复现流程。

## 1. 项目流程

```text
Task1: 培养方案课程信息 -> 课程 18 维能力权重
Task2: 学生成绩 + Task1 能力权重 + 就业去向 -> CatBoost 毕业去向预测模型
Task3: 当前学生成绩 + Task1 能力权重 + Task2 模型 -> 去向预测 + 未修必修课分数反推
```

主入口脚本：

```text
task1_build_ability_weights.py
task2_train_destination_model.py
task3_predict_and_inverse_search.py
```

历史实验脚本已放入 `archive/`，不作为主入口。

## 2. 目录结构

```text
Task_revise/
├── task1_build_ability_weights.py
├── task2_train_destination_model.py
├── task3_predict_and_inverse_search.py
├── normalize_ability_weights.py
├── test_script.py
├── requirements.txt
├── README.md
├── Data/
│   ├── Task1/
│   ├── Task2/
│   └── Task3/
├── result/
│   ├── Task1/
│   ├── Task2/
│   └── Task3/
└── Material/
```

GitHub 仓库中只保留 `Data/` 的目录结构，不上传真实数据文件。`result/` 和 `Material/` 默认不上传。

## 3. 环境配置

推荐 Python 3.11。

### macOS + VSCode

在 VSCode 终端中执行：

```bash
git clone https://github.com/woruqingshan/BuTP-Grade-Prediction.git
cd BuTP-Grade-Prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

在 VSCode 中选择解释器：

```text
Command Palette -> Python: Select Interpreter -> .venv/bin/python
```

验证环境：

```bash
python -m py_compile task2_train_destination_model.py task3_predict_and_inverse_search.py
python task3_predict_and_inverse_search.py --help
```

### Windows PowerShell

在项目目录执行：

```powershell
cd C:\Users\siyuen\Desktop\all_code\Python\Toolbox\code\Main_Function\Task_revise
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果 PowerShell 阻止激活脚本，当前窗口临时放开：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

验证环境：

```powershell
python -m py_compile task2_train_destination_model.py task3_predict_and_inverse_search.py
python task3_predict_and_inverse_search.py --help
```

## 4. 数据准备

由于数据包含学生成绩、学号、就业去向等敏感信息，仓库不会上传真实数据。复现时需要把本地数据放回对应目录。

### Task1 数据

Task1 输入目录：

```text
Data/Task1/{year}/prime/
Data/Task1/{year}/chinese/
```

Task1 输出目录：

```text
result/Task1/
```

输出文件格式：

```text
result/Task1/{year}_{major}_result.xlsx
```

示例：

```text
result/Task1/2025_ai_result.xlsx
result/Task1/2025_ee_result.xlsx
result/Task1/2025_iot_result.xlsx
result/Task1/2025_tewm_result.xlsx
```

Task2 和 Task3 都依赖 Task1 输出的课程能力权重文件。

### Task2 数据

Task2 默认读取：

```text
Data/Task2/2020/
Data/Task2/2021/
result/Task1/{year}_{major}_result.xlsx
```

每个 `Data/Task2/{year}/` 下需要包含：

```text
*就业去向*.xlsx
成绩文件.xlsx
```

代码会自动选择：

```text
*就业去向*.xlsx 作为标签文件
同目录下非就业去向 xlsx 作为成绩文件
```

### Task3 数据

Task3 是当前最关键的复现入口。运行 Task3 前需要准备以下文件。

1. 学生成绩文件：

```text
Data/Task3/{cohort_year}/{scores_file}
```

示例：

```text
Data/Task3/2025/Cohort2025_masked Apr26.xlsx
```

运行参数中 `--scores` 是相对 `Data/Task3/` 的路径，所以示例参数应写成：

```text
2025/Cohort2025_masked Apr26.xlsx
```

成绩文件名必须包含 `Cohort{year}`，例如 `Cohort2025`，代码会从文件名解析年级。

2. Task1 能力权重文件：

```text
result/Task1/{cohort_year}_{major}_result.xlsx
```

如果成绩文件中包含 `ai`、`ee`、`iot`、`tewm` 四个专业，则至少需要：

```text
result/Task1/2025_ai_result.xlsx
result/Task1/2025_ee_result.xlsx
result/Task1/2025_iot_result.xlsx
result/Task1/2025_tewm_result.xlsx
```

3. Task2 模型文件：

```text
result/Task2/task2_destination_catboost_23feat.cbm
result/Task2/task2_destination_model_meta_23feat.json
```

当前代码也兼容旧文件名：

```text
result/Task2/Task2_catboost_2020_18D_19feat.cbm
result/Task2/Task2_model_meta.json
```

4. 培养方案文件：

```text
Data/Task3/{cohort_year}/{cohort_year}级{专业中文名}培养方案.xlsx
```

专业映射：

```text
ai   -> 智能科学与技术
iot  -> 物联网工程
ee   -> 电子信息工程
tewm -> 电信工程及管理
```

示例：

```text
Data/Task3/2025/2025级智能科学与技术培养方案.xlsx
Data/Task3/2025/2025级电子信息工程培养方案.xlsx
Data/Task3/2025/2025级物联网工程培养方案.xlsx
Data/Task3/2025/2025级电信工程及管理培养方案.xlsx
```

## 5. Task1 使用

Task1 用于从课程信息生成课程能力权重。当前默认复现可以先不运行 Task1，只要 `result/Task1/` 下已有对应结果即可。

运行示例：

```bash
python task1_build_ability_weights.py --base_dir "Data/Task1/2023" --result_dir "result/Task1"
```

Task1 会在 `Data/Task1/{year}/prime/` 下交互式选择课程 Excel。如果 `chinese/` 下已有对应中文文件，会跳过翻译阶段。

注意：完整运行 Task1 可能需要额外依赖 `sentence-transformers`、`torch`、`requests`。当前 `requirements.txt` 只保证 Task2 / Task3 最小运行环境。

## 6. Task2 使用

Task2 用于训练毕业去向预测模型。

运行：

```bash
python task2_train_destination_model.py
```

输入：

```text
Data/Task2/2020/
Data/Task2/2021/
result/Task1/{year}_{major}_result.xlsx
```

输出：

```text
result/Task2/task2_destination_catboost_23feat.cbm
result/Task2/task2_destination_model_meta_23feat.json
```

兼容输出：

```text
result/Task2/Task2_catboost_2020_18D_19feat.cbm
result/Task2/Task2_model_meta.json
```

标签定义：

```text
1 = 保研
2 = 出国 / 境外留学
3 = 就业
```

常用修改位置：

```text
task2_train_destination_model.py
grid_search_catboost_model()        # CatBoost 参数网格
compute_class_weights(class2_boost) # 类别权重，当前 class2_boost=1.7
```

## 7. Task2 特征定义

Task2 模型当前输入是 23 维特征。

`Ability_1 ~ Ability_18` 是学生级别 18 维能力向量，由学生课程成绩、课程能力权重和课程学分加权平均得到：

```text
Ability_k = sum(score_c * ability_c[k] * credit_c) / sum(credit_c)
```

`Ability_19 ~ Ability_23` 是从 18 维能力向量派生出的 5 个组合特征：

```text
Ability_19 = mean(Ability_1, Ability_2)
Ability_20 = mean(Ability_3, Ability_4)
Ability_21 = mean(Ability_7, Ability_8, Ability_9, Ability_16, Ability_17)
Ability_22 = mean(Ability_5, Ability_6, Ability_12, Ability_13, Ability_14, Ability_15)
Ability_23 = mean(Ability_10, Ability_11, Ability_18)
```

因此，23 维不是新的原始能力定义，而是：

```text
18 个原始能力维度 + 5 个派生聚合维度
```

## 8. Task3 使用

Task3 用于对当前学生成绩做毕业去向预测，并对未修必修课进行统一分数反推。

推荐运行命令：

```bash
python task3_predict_and_inverse_search.py --scores "2025/Cohort2025_masked Apr26.xlsx" --model_dir "result/Task2" --out_dir "result/Task3/latest"
```

参数说明：

```text
--scores     学生成绩文件，相对 Data/Task3/ 的路径
--model_dir  Task2 模型目录，默认 result/Task2
--out_dir    Task3 输出目录，默认 result/Task3/latest
--min_grade  反推搜索最低分，默认 60
--max_grade  反推搜索最高分，默认 98
```

以上命令实际读取：

```text
Data/Task3/2025/Cohort2025_masked Apr26.xlsx
result/Task2/task2_destination_catboost_23feat.cbm
result/Task2/task2_destination_model_meta_23feat.json
result/Task1/2025_{major}_result.xlsx
Data/Task3/2025/2025级{专业中文名}培养方案.xlsx
```

Task3 输出文件保存到 `--out_dir` 指定目录，例如：

```text
result/Task3/latest/Cohort2025_Predictions_ai.xlsx
result/Task3/latest/Cohort2025_Predictions_ee.xlsx
result/Task3/latest/Cohort2025_Predictions_iot.xlsx
result/Task3/latest/Cohort2025_Predictions_tewm.xlsx
result/Task3/latest/Cohort2025_Predictions_all_majors.xlsx
```

另外，Task3 会输出每个专业识别到的必修课快照：

```text
result/Task3/required_course_snapshots/{year}_{major}_required_courses.txt
```

每个预测 Excel 通常包含：

```text
Predictions
UniformThresholds
```

关键输出字段：

```text
SNH
Major
prediction
current_prob1
current_prob2
current_prob3
target1_min_required_score
target2_min_required_score
Cost_1
Cost_2
Ranges_1
Ranges_2
C1 ~ C23
必修课程编号列
```

其中：

```text
prediction = 当前预测毕业去向
current_prob1 / current_prob2 / current_prob3 = 当前属于 1/2/3 类的概率
target1_min_required_score = 达到保研目标所需的未修必修课统一最低分
target2_min_required_score = 达到出国目标所需的未修必修课统一最低分
C1 ~ C23 = 当前学生能力特征
必修课程编号列 = 已修课程为空，未修课程填 -1
```

## 9. 复现检查清单

运行 Task3 前建议检查：

```text
[ ] 已激活虚拟环境
[ ] 已执行 pip install -r requirements.txt
[ ] Data/Task3/{year}/ 下存在成绩文件
[ ] 成绩文件名包含 Cohort{year}
[ ] result/Task1/ 下存在对应年份和专业的能力权重
[ ] result/Task2/ 下存在模型文件和元数据文件
[ ] Data/Task3/{year}/ 下存在对应专业培养方案
[ ] --out_dir 指向一个可写目录
```

## 10. 常见问题

### 找不到 Task1 权重文件

检查：

```text
result/Task1/{cohort_year}_{major}_result.xlsx
```

例如运行 2025 级 AI 专业时，需要：

```text
result/Task1/2025_ai_result.xlsx
```

### 找不到 Task2 模型

检查：

```text
result/Task2/task2_destination_catboost_23feat.cbm
result/Task2/task2_destination_model_meta_23feat.json
```

如果只有旧文件名，当前代码仍可兼容：

```text
result/Task2/Task2_catboost_2020_18D_19feat.cbm
result/Task2/Task2_model_meta.json
```

### 成绩文件年份解析失败

Task3 会从文件名解析 `Cohort{year}`。文件名必须包含类似：

```text
Cohort2025
```

### 培养方案文件找不到

检查路径和中文专业名：

```text
Data/Task3/{cohort_year}/{cohort_year}级{专业中文名}培养方案.xlsx
```

### Excel 列名不匹配

成绩文件至少需要包含能匹配到以下含义的列：

```text
SNH / Student_ID / 学号
Current_Major / Major / 专业
course_id / Course_ID / 课程编号 / 课程号
Score / Final_Score / 成绩 / Grade
Credit / 学分
Course_Attribute / 课程属性
```

## 11. GitHub 上传说明

本仓库不上传真实数据和结果文件。

`.gitignore` 当前规则：

```text
Data/ 下真实文件不上传，只保留 .gitkeep 目录结构
Material/ 不上传
result/ 不上传
.venv/ 不上传
__pycache__/ 不上传
archive/ 不上传
```

上传前建议执行：

```bash
git status --short
git add .
git status --short
```

确认没有出现 `.xlsx`、`.csv`、`.cbm`、学生成绩、学号、就业去向等敏感文件后再提交。
