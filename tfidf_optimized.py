import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer

# 数据清洗函数（按照实验方法说明）
def clean_text(text):
    # 1. 使用BeautifulSoup去除HTML标签（保留纯文本）
    text = BeautifulSoup(text, 'html.parser').get_text()
    
    # 2. 将非字母字符替换为空格（仅保留A-Z/a-z）
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    
    # 3. 统一转小写
    text = text.lower()
    
    # 4. 合并多余空白
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# 主函数
def main():
    # 1. 从Kaggle下载并解压数据（已在本地）
    print("=" * 60)
    print("实验流程")
    print("=" * 60)
    print("\n步骤1: 读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    print(f"训练集大小: {len(train_data)}")
    print(f"测试集大小: {len(test_data)}")
    
    # 2. 文本预处理
    print("\n步骤2: 文本预处理...")
    print("  - 使用BeautifulSoup去除HTML标签")
    print("  - 将非字母字符替换为空格（仅保留A-Z/a-z）")
    print("  - 统一转小写并合并多余空白")
    
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    
    # 3. 使用TF-IDF短语模式提取特征
    print("\n步骤3: 提取TF-IDF特征（短语模式n-gram）...")
    tfidf = TfidfVectorizer(
        ngram_range=(1, 3),  # 1-gram、2-gram、3-gram，短语模式
        max_features=15000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    
    X_train = tfidf.fit_transform(train_data['cleaned_review'])
    X_test = tfidf.transform(test_data['cleaned_review'])
    y_train = train_data['sentiment'].values
    
    print(f"  - 特征维度: {X_train.shape}")
    
    # 4. 使用分层5折交叉验证评估不同参数
    print("\n步骤4: 使用分层5折交叉验证评估逻辑回归模型...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 测试不同的C值
    best_score = 0
    best_C = 1.0
    for C in [1.0, 2.0, 3.0, 5.0]:
        clf = LogisticRegression(C=C, max_iter=2000, random_state=42)
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='roc_auc')
        mean_score = np.mean(scores)
        print(f"  C={C}: 平均 ROC-AUC = {mean_score:.6f} (±{np.std(scores):.6f})")
        if mean_score > best_score:
            best_score = mean_score
            best_C = C
    
    print(f"\n  最优参数: C={best_C}, ROC-AUC={best_score:.6f}")
    
    # 5. 在全训练集上训练最终模型
    print(f"\n步骤5: 使用最优参数 Logistic Regression(C={best_C}) 在全训练集上训练...")
    final_model = LogisticRegression(C=best_C, max_iter=2000, random_state=42)
    final_model.fit(X_train, y_train)
    
    # 6. 在测试集上预测并生成submission文件
    print("\n步骤6: 在测试集上预测并生成submission文件...")
    test_pred = final_model.predict(X_test)
    
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('tfidf_optimized_submission.csv', index=False)
    print("  submission文件已生成: tfidf_optimized_submission.csv")
    
    # 验证模型在训练集上的表现
    train_pred = final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_pred)
    print(f"\n训练集 ROC-AUC: {train_auc:.6f}")
    
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print("文本预处理: BeautifulSoup去HTML + 非字母转空格 + 转小写 + 合并空白")
    print("特征表示: TF-IDF n-gram特征 (n=1,2,3), max_features=15000")
    print(f"分类模型: 逻辑回归 (C={best_C})")
    print(f"5折交叉验证 ROC-AUC: {best_score:.6f}")
    print("=" * 60)

if __name__ == "__main__":
    main()