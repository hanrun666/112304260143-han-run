import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup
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
    # 使用BeautifulSoup去除HTML标签
    text = BeautifulSoup(text, 'html.parser').get_text()
    # 将非字母字符替换为空格（仅保留A-Z/a-z）
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    # 统一转小写
    text = text.lower()
    # 合并多余空白
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 主函数
def main():
    print("=" * 70)
    print("优化实验流程")
    print("=" * 70)
    
    # 1. 读取数据
    print("\n步骤1: 读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    print(f"训练集大小: {len(train_data)}, 测试集大小: {len(test_data)}")
    
    # 2. 文本预处理
    print("\n步骤2: 文本预处理...")
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    
    # 3. 测试不同的TF-IDF参数
    print("\n步骤3: 测试不同的TF-IDF配置...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    best_score = 0
    best_config = None
    
    # 测试不同的n-gram范围和特征数量
    configs = [
        {'ngram_range': (1, 3), 'max_features': 15000, 'min_df': 2},
        {'ngram_range': (1, 4), 'max_features': 20000, 'min_df': 2},
        {'ngram_range': (1, 3), 'max_features': 25000, 'min_df': 1},
    ]
    
    for i, config in enumerate(configs):
        print(f"\n配置 {i+1}: ngram={config['ngram_range']}, features={config['max_features']}, min_df={config['min_df']}")
        
        tfidf = TfidfVectorizer(
            ngram_range=config['ngram_range'],
            max_features=config['max_features'],
            min_df=config['min_df'],
            max_df=0.95,
            sublinear_tf=True,
            stop_words=None
        )
        
        X_train = tfidf.fit_transform(train_data['cleaned_review'])
        y_train = train_data['sentiment'].values
        
        # 测试不同的C值
        for C in [2.0, 3.0, 4.0, 5.0]:
            clf = LogisticRegression(C=C, max_iter=3000, random_state=42, solver='lbfgs')
            scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='roc_auc')
            mean_score = np.mean(scores)
            
            print(f"  C={C}: ROC-AUC = {mean_score:.6f} (±{np.std(scores):.6f})")
            
            if mean_score > best_score:
                best_score = mean_score
                best_config = {
                    **config,
                    'C': C,
                    'score': mean_score
                }
                print(f"    [更新最优] {best_config}")
    
    # 4. 使用最优配置重新训练
    print(f"\n步骤4: 使用最优配置重新训练...")
    print(f"最优配置: {best_config}")
    
    tfidf = TfidfVectorizer(
        ngram_range=best_config['ngram_range'],
        max_features=best_config['max_features'],
        min_df=best_config['min_df'],
        max_df=0.95,
        sublinear_tf=True
    )
    
    X_train = tfidf.fit_transform(train_data['cleaned_review'])
    X_test = tfidf.transform(test_data['cleaned_review'])
    y_train = train_data['sentiment'].values
    
    print(f"特征维度: {X_train.shape}")
    
    final_model = LogisticRegression(C=best_config['C'], max_iter=3000, random_state=42, solver='lbfgs')
    final_model.fit(X_train, y_train)
    
    # 5. 预测并生成提交
    print("\n步骤5: 预测测试集并生成submission文件...")
    test_pred = final_model.predict(X_test)
    
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('final_submission.csv', index=False)
    print("提交文件已生成: final_submission.csv")
    
    # 训练集验证
    train_pred = final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_pred)
    print(f"\n训练集 ROC-AUC: {train_auc:.6f}")
    print(f"交叉验证 ROC-AUC: {best_score:.6f}")
    
    print("\n" + "=" * 70)
    print("优化实验完成")
    print("=" * 70)

if __name__ == "__main__":
    main()