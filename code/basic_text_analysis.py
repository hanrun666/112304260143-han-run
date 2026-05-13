import pandas as pd
import numpy as np
import re
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer

# 停用词列表
STOP_WORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'with', 'by',
    'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might',
    'must', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we',
    'they', 'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how'
}

# 数据清洗函数
def clean_text(text):
    # 1. 去除标点或特殊符号
    text = re.sub(r'[^\w\s]', ' ', text)
    # 2. 转小写
    text = text.lower()
    # 3. 分词
    words = text.split()
    # 4. 去停用词
    words = [word for word in words if word not in STOP_WORDS]
    return ' '.join(words)

# 主函数
def main():
    # 读取数据
    print("读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    
    # 文本预处理
    print("文本预处理...")
    print("  1. 分词")
    print("  2. 去停用词")
    print("  3. 去除标点或特殊符号")
    print("  4. 转小写")
    
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    
    # 使用TF-IDF提取特征（短语模式）
    print("提取TF-IDF特征（短语模式）...")
    tfidf = TfidfVectorizer(
        ngram_range=(1, 3),  # 1-gram、2-gram和3-gram，短语模式
        max_features=15000,
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        norm='l2'
    )
    
    # 拟合并转换训练数据
    X_train = tfidf.fit_transform(train_data['cleaned_review'])
    y_train = train_data['sentiment'].values
    
    # 转换测试数据
    X_test = tfidf.transform(test_data['cleaned_review'])
    
    # 分割训练集和验证集
    X_train_split, X_val, y_train_split, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # 使用网格搜索优化逻辑回归参数
    print("优化逻辑回归参数...")
    param_grid = {
        'C': [0.5, 1.0, 1.5, 2.0, 3.0],
        'solver': ['lbfgs', 'liblinear']
    }
    
    lr_model = LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced')
    grid_search = GridSearchCV(lr_model, param_grid, cv=3, scoring='roc_auc', n_jobs=-1, verbose=1)
    grid_search.fit(X_train_split, y_train_split)
    
    print(f"最优参数: {grid_search.best_params_}")
    print(f"最优CV ROC-AUC: {grid_search.best_score_:.6f}")
    
    # 使用最优模型
    best_model = grid_search.best_estimator_
    
    # 验证模型
    print("验证模型...")
    y_pred = best_model.predict(X_val)
    y_pred_proba = best_model.predict_proba(X_val)[:, 1]
    accuracy = accuracy_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_pred_proba)
    print(f"验证集准确率: {accuracy:.4f}")
    print(f"验证集ROC-AUC: {auc:.6f}")
    print("分类报告:")
    print(classification_report(y_val, y_pred))
    
    # 在全量训练数据上重新训练
    print("在全量训练数据上重新训练...")
    final_model = LogisticRegression(
        C=grid_search.best_params_['C'],
        solver=grid_search.best_params_['solver'],
        max_iter=2000,
        random_state=42,
        class_weight='balanced'
    )
    final_model.fit(X_train, y_train)
    
    # 预测测试数据
    print("预测测试数据...")
    test_pred = final_model.predict(X_test)
    
    # 生成提交文件
    print("生成提交文件...")
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('tfidf_optimized_submission.csv', index=False)
    print("提交文件已生成: tfidf_optimized_submission.csv")

if __name__ == "__main__":
    main()