import pandas as pd
import numpy as np
import re
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer

# 停用词列表（保留否定词）
STOP_WORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'with', 'by',
    'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might',
    'must', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we',
    'they', 'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how'
}

# 数据清洗函数
def clean_text(text):
    # 去 HTML
    text = re.sub(r'<[^>]+>', '', text)
    # 转小写
    text = text.lower()
    # 正则切词
    words = re.findall(r'\b\w+\b', text)
    # 去停用词（保留否定词）
    words = [word for word in words if word not in STOP_WORDS]
    return ' '.join(words)

# 主函数
def main():
    # 1. 读取训练集、测试集
    print("读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    
    # 2. 对文本进行预处理
    print("文本预处理...")
    print("  - 去 HTML")
    print("  - 转小写")
    print("  - 正则切词")
    print("  - 去停用词（保留否定词）")
    
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    
    # 3. 使用TF-IDF短语模式提取特征
    print("\n提取TF-IDF特征（短语模式n-gram）...")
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
    
    print(f"特征维度: {X_train.shape}")
    
    # 4. 使用分层5折交叉验证评估不同分类器
    print("\n使用分层5折交叉验证评估不同分类器...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 定义分类器（简单模型）
    classifiers = {
        'Logistic Regression(C=1.0)': LogisticRegression(C=1.0, max_iter=2000, random_state=42),
        'Logistic Regression(C=2.0)': LogisticRegression(C=2.0, max_iter=2000, random_state=42),
        'Logistic Regression(C=3.0)': LogisticRegression(C=3.0, max_iter=2000, random_state=42)
    }
    
    # 评估每个分类器
    results = {}
    for name, clf in classifiers.items():
        print(f"\n评估 {name}...")
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='roc_auc')
        results[name] = scores
        print(f"  ROC-AUC 分数: {scores}")
        print(f"  平均 ROC-AUC: {np.mean(scores):.6f} (±{np.std(scores):.6f})")
    
    # 5. 选取最优模型
    print("\n模型对比结果:")
    best_name = max(results, key=lambda k: np.mean(results[k]))
    for name, scores in results.items():
        marker = " <-- 最优" if name == best_name else ""
        print(f"  {name}: 平均 {np.mean(scores):.6f} (±{np.std(scores):.6f}){marker}")
    
    # 6. 在全训练集上训练最优模型
    best_C = 2.0 if 'Logistic Regression(C=2.0)' == best_name else (3.0 if 'Logistic Regression(C=3.0)' == best_name else 1.0)
    print(f"\n使用最优模型 Logistic Regression(C={best_C}) 在全训练集上训练...")
    final_model = LogisticRegression(C=best_C, max_iter=2000, random_state=42)
    final_model.fit(X_train, y_train)
    
    # 7. 对测试集预测并生成 submission 文件
    print("\n预测测试集并生成 submission 文件...")
    test_pred = final_model.predict(X_test)
    
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('tfidf_phrase_submission.csv', index=False)
    print("submission 文件已生成: tfidf_phrase_submission.csv")
    
    # 验证模型在训练集上的表现
    train_pred = final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_pred)
    print(f"训练集 ROC-AUC: {train_auc:.6f}")

if __name__ == "__main__":
    main()