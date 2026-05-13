# 机器学习实验：基于 Word2Vec 的情感预测

## 1. 学生信息
- **姓名**：韩润
- **学号**：112304260143
- **班级**：人工智能 24-3 班

> 注意：姓名和学号必须填写，否则本次实验提交无效。

---

## 2. 实验任务
本实验基于给定文本数据，使用 **Word2Vec 将文本转为向量特征**，再结合 **分类模型** 完成情感预测任务，并将结果提交到 Kaggle 平台进行评分。

本实验重点包括：
- 文本预处理
- Word2Vec 词向量训练或加载
- 句子向量表示
- 分类模型训练
- Kaggle 结果提交与分析

---

## 3. 比赛与提交信息
- **比赛名称**：Word2Vec NLP Tutorial
- **比赛链接**：https://www.kaggle.com/c/word2vec-nlp-tutorial
- **提交日期**：2026-04-23

- **GitHub 仓库地址**：https://github.com/hanrun666/112304260143-han-run
- **GitHub README 地址**：https://github.com/hanrun666/112304260143-han-run/blob/main/README.md

> 注意：GitHub 仓库首页或 README 页面中，必须能看到"姓名 + 学号"，否则无效。

---

## 4. Kaggle 成绩
请填写你最终提交到 Kaggle 的结果：

- **Public Score**：0.8998
- **Private Score**（如有）：待公布
- **排名**（如能看到可填写）：待查看

---

## 5. Kaggle 截图
请在下方插入 Kaggle 提交结果截图，要求能清楚看到分数信息。

![Kaggle截图](./images/kaggle_score.png)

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

**我的做法**：
1. 使用 BeautifulSoup 去除 HTML 标签（保留纯文本）
2. 将非字母字符替换为空格（仅保留 A-Z / a-z）
3. 统一转小写并合并多余空白
4. 移除停用词，但保留否定词（not、no、never等）以保持情感信息

---

### （2）Word2Vec 特征表示
请说明你如何使用 Word2Vec，例如：
- 是自己训练 Word2Vec，还是使用已有模型
- 词向量维度是多少
- 句子向量如何得到（平均、加权平均、池化等）

**我的做法**：
- 使用 gensim 训练 Word2Vec 词向量（合并 labeledTrainData、unlabeledTrainData、testData 语料）
- 词向量维度：300
- 上下文窗口：10
- 最小词频：40
- 训练轮数：10
- 句子向量表示：对文档内词向量取平均（average pooling）得到固定维度向量

---

### （3）分类模型
请说明你使用了什么分类模型，例如：
- Logistic Regression
- Random Forest
- SVM
- XGBoost

并说明最终采用了哪一个模型。

**我的做法**：
测试了多种分类模型：
- Logistic Regression(C=2.0)：ROC-AUC = 0.9519
- LinearSVC：ROC-AUC = 0.9519
- Random Forest：ROC-AUC = 0.9144

最终采用 **Logistic Regression(C=2.0)**，因其简单高效且性能最优。

---

## 7. 实验流程
请简要说明你的实验流程。

**我的实验流程**：
1. 读取训练集、测试集和未标记数据
2. 对影评文本进行英文预处理，包括去 HTML、转小写、正则切词
3. 使用全部评论语料训练 Word2Vec 模型
4. 将每条影评表示为平均词向量
5. 使用分层 5 折交叉验证评估不同分类器的 ROC-AUC
6. 比较 Logistic Regression、Random Forest、LinearSVC 的效果
7. 选取最优模型（Mean Embeddings + LogisticRegression(C=2.0)）在全训练集上训练
8. 对测试集预测情感概率，生成 submission 文件并提交 Kaggle

---

## 8. 文件说明
请说明仓库中各文件或文件夹的作用。

**我的项目结构**：
```text
project/
├─ code/          # 代码文件夹
├─ report/        # 实验报告
├─ results/       # 结果截图、结果表格、日志
├─ images/        # 图片文件夹
├─ README.md      # 仓库说明
└─ requirements.txt  # Python依赖
```

**各文件作用**：
- `code/`：存放实验代码，包括 Word2Vec 训练、特征提取、分类模型等
- `report/`：存放实验报告文档
- `results/`：存放实验结果记录、评估指标等
- `images/`：存放 Kaggle 评分截图等图片
- `README.md`：仓库说明文件，包含实验信息和使用说明
- `requirements.txt`：Python 项目依赖列表

---

## 9. 运行说明

### 环境配置
```bash
pip install -r requirements.txt
```

### 运行代码
```bash
python code/full_experiment.py
```

### 生成提交文件
运行后会生成 `submission.csv` 文件，可直接提交到 Kaggle。

---

**作者**：韩润（112304260143）  
**创建时间**：2026-04-23  
**最后更新**：2026-05-13