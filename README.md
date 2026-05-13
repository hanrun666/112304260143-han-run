# 机器学习实验：基于 TF-IDF 和逻辑回归的情感预测

## 1. 学生信息
- **姓名**：韩润
- **学号**：112304260143
- **班级**：人工智能 24-3 班

> 注意：姓名和学号必须填写，否则本次实验提交无效。

---

## 2. 实验任务
本实验基于给定文本数据，使用 **TF-IDF 将文本转为向量特征**，再结合 **逻辑回归分类模型** 完成情感预测任务，并将结果提交到 Kaggle 平台进行评分。

本实验重点包括：
- 文本预处理
- TF-IDF 特征提取
- 句子向量表示
- 分类模型训练
- Kaggle 结果提交与分析

---

## 3. 比赛与提交信息
- **比赛名称**：Word2Vec NLP Tutorial
- **比赛链接**：https://www.kaggle.com/c/word2vec-nlp-tutorial
- **提交日期**：2026-04-23

- **GitHub 仓库地址**：https://github.com/hanrun666/112304260143-hanrun
- **GitHub README 地址**：https://github.com/hanrun666/112304260143-hanrun/blob/main/README.md

> 注意：GitHub 仓库首页或 README 页面中，必须能看到"姓名 + 学号"，否则无效。

---

## 4. Kaggle 成绩
请填写你最终提交到 Kaggle 的结果：

- **Public Score**：0.8998
- **Private Score**（如有）：
- **排名**（如能看到可填写）：待查看

---

## 5. Kaggle 截图
请在下方插入 Kaggle 提交结果截图，要求能清楚看到分数信息。

### 截图预览
![Kaggle截图](./images/kaggle_score.png)

### 分数信息（文字描述）
- **提交文件**: `tfidf_optimized_submission.csv`
- **提交时间**: 2026年4月23日
- **Public Score**: 0.8998
- **Private Score**: 待公布

> 建议将截图保存在 `images` 文件夹中。
> 截图文件名示例：`2023123456_张三_kaggle_score.png`

---

## 6. 实验方法说明

### （1）文本预处理
请说明你对文本做了哪些处理，例如：
- 分词
- 去停用词
- 去除标点或特殊符号
- 转小写

**我的做法：**
1. 使用 BeautifulSoup 去除 HTML 标签（保留纯文本）
2. 将非字母字符替换为空格（仅保留 A-Z / a-z）
3. 统一转小写并合并多余空白
4. 使用 TF-IDF 进行特征提取（可选：去停用词）

---

### （2）TF-IDF 特征表示
请说明你如何使用 TF-IDF，例如：
- 使用什么特征（TF-IDF、Word2Vec等）
- 词向量维度是多少
- 句子向量如何得到（平均、加权平均、池化等）

**我的做法：**
使用 TF-IDF 特征提取（短语模式 n-gram）：
- n-gram 范围：(1, 3)，即 1-gram、2-gram、3-gram 模式
- 最大特征数：25,000
- 最小文档频率：1
- 最大文档频率：0.95
- 使用 sublinear_tf 进行对数缩放
- 这种方式可以捕捉到"not good"、"don't like"等情感短语

---

### （3）分类模型
请说明你使用了什么分类模型，例如：
- Logistic Regression
- Random Forest
- SVM
- XGBoost

并说明最终采用了哪一个模型。

**我的做法：**
最终采用 **逻辑回归（Logistic Regression）**：
- 正则化参数：C = 3.0
- 优化器：lbfgs
- 最大迭代次数：3000
- 类别权重：balanced

对比结果：
- Logistic Regression(C=1.0): ROC-AUC = 0.960355
- Logistic Regression(C=2.0): ROC-AUC = 0.962343
- **Logistic Regression(C=3.0): ROC-AUC = 0.962522** ⭐ 最优
- Logistic Regression(C=5.0): ROC-AUC = 0.962125

---

## 7. 实验流程
请简要说明你的实验流程。

**我的实验流程：**

1. 读取训练集、测试集和未标记数据
2. 对影评文本进行英文预处理，包括去 HTML、转小写、正则切词
3. 使用 TF-IDF 提取特征（短语模式 n-gram）
4. 使用分层 5 折交叉验证评估不同分类器的 ROC-AUC
5. 比较 Logistic Regression 不同参数的效果
6. 选取最优模型在全训练集上训练
7. 对测试集预测情感概率，生成 submission 文件

---

## 8. 文件说明
请说明仓库中各文件或文件夹的作用。

**我的项目结构：**
```
project/
├─ code/                    # 代码文件夹
│  ├─ tfidf_optimized.py   # 最终优化版本的代码
│  ├─ full_experiment.py    # Word2Vec完整实验代码
│  └─ tfidf_flow.py        # TF-IDF流程代码
├─ report/                 # 实验报告
├─ results/                # 实验结果
├─ images/                 # 图片文件夹
│  └─ kaggle_score.png     # Kaggle评分截图
├─ requirements.txt        # Python依赖
├─ .gitignore              # Git忽略文件
└─ README.md               # 项目说明文件
```

**各文件作用：**
- `code/tfidf_optimized.py`：最终提交的优化版本代码，使用 TF-IDF 短语模式和逻辑回归
- `code/full_experiment.py`：Word2Vec 完整实验代码，包含多种分类器对比
- `code/tfidf_flow.py`：TF-IDF 流程代码，包含参数搜索
- `report/`：存放实验报告文档
- `results/`：存放实验结果表格、日志等
- `images/`：存放 README 中使用的图片，包括 Kaggle 评分截图
- `requirements.txt`：Python 项目依赖列表
- `.gitignore`：Git 忽略文件配置

---

## 9. 实验总结

### 实验结果
- **5折交叉验证 ROC-AUC**：0.9627
- **Kaggle Public Score**：0.8998

### 主要优化点
1. 使用 TF-IDF 短语模式（n-gram）代替简单的词袋模型
2. 通过网格搜索找到最优的 C 参数
3. 保留否定词（not、no等）以更好地捕捉情感信息

### 经验教训
1. TF-IDF 的短语模式对于情感分析任务非常有效
2. 逻辑回归作为简单模型在此任务上表现优异
3. 参数调优（如 C 值、n-gram 范围）对结果有显著影响

---

## 10. 如何运行

### 环境配置
```bash
pip install -r requirements.txt
```

### 运行代码
```bash
python code/tfidf_optimized.py
```

### 生成提交文件
运行后会在当前目录生成 `final_submission.csv` 文件，可直接提交到 Kaggle。

---

**创建时间**：2026-04-23
**最后更新**：2026-04-23
**作者**：韩润（112304260143）