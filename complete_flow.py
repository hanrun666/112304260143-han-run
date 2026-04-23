import pandas as pd
import numpy as np
import re
import os
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# 数据清洗函数
def clean_text(text):
    # 去 HTML
    text = re.sub(r'<[^>]+>', '', text)
    # 转小写
    text = text.lower()
    # 正则切词
    words = re.findall(r'\b\w+\b', text)
    return words

# 计算句子的平均词向量
def get_sentence_embedding(words, model, vector_size):
    embeddings = []
    for word in words:
        if word in model.wv:
            embeddings.append(model.wv[word])
    if not embeddings:
        return np.zeros(vector_size)
    return np.mean(embeddings, axis=0)

# 主函数
def main():
    # 1. 读取训练集、测试集和未标记数据
    print("读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    unlabeled_data = pd.read_csv('word2vec-nlp-tutorial/unlabeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    
    # 2. 对文本进行预处理
    print("文本预处理...")
    print("  - 去 HTML")
    print("  - 转小写")
    print("  - 正则切词")
    
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    unlabeled_data['cleaned_review'] = unlabeled_data['review'].apply(clean_text)
    
    # 3. 使用全部评论语料训练 Word2Vec 模型
    print("训练 Word2Vec 模型...")
    all_sentences = (train_data['cleaned_review'].tolist() + 
                     unlabeled_data['cleaned_review'].tolist() + 
                     test_data['cleaned_review'].tolist())
    
    vector_size = 300
    model = Word2Vec(
        sentences=all_sentences,
        vector_size=vector_size,
        window=10,
        min_count=40,
        workers=4,
        epochs=10,
        sg=1,  # Skip-gram
        hs=1,  # Hierarchical Softmax
        sample=0.001
    )
    
    # 4. 将每条文本表示为平均词向量
    print("计算平均词向量...")
    X_train = np.array([get_sentence_embedding(words, model, vector_size) for words in train_data['cleaned_review']])
    X_test = np.array([get_sentence_embedding(words, model, vector_size) for words in test_data['cleaned_review']])
    y_train = train_data['sentiment'].values
    
    # 标准化
    print("标准化特征...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 5. 使用分层5折交叉验证评估不同分类器
    print("\n使用分层5折交叉验证评估不同分类器...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 定义分类器
    classifiers = {
        'Logistic Regression(C=2.0)': LogisticRegression(C=2.0, max_iter=2000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'LinearSVC': LinearSVC(C=1.0, max_iter=2000, random_state=42)
    }
    
    # 评估每个分类器
    results = {}
    for name, clf in classifiers.items():
        print(f"\n评估 {name}...")
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='roc_auc')
        results[name] = scores
        print(f"  ROC-AUC 分数: {scores}")
        print(f"  平均 ROC-AUC: {np.mean(scores):.6f} (±{np.std(scores):.6f})")
    
    # 6. 比较效果，选取最优模型
    print("\n模型对比结果:")
    for name, scores in results.items():
        print(f"  {name}: 平均 {np.mean(scores):.6f} (±{np.std(scores):.6f})")
    
    # 7. 选取最优模型 Mean Embeddings + LogisticRegression(C=2.0) 在全训练集上训练
    print("\n使用最优模型 Mean Embeddings + LogisticRegression(C=2.0) 在全训练集上训练...")
    final_model = LogisticRegression(C=2.0, max_iter=2000, random_state=42)
    final_model.fit(X_train, y_train)
    
    # 8. 对测试集预测情感概率，生成 submission 文件
    print("\n预测测试集并生成 submission 文件...")
    test_pred = final_model.predict(X_test)
    
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('word2vec_logistic_submission.csv', index=False)
    print("submission 文件已生成: word2vec_logistic_submission.csv")
    
    # 验证一下模型在训练集上的表现
    train_pred = final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_pred)
    print(f"训练集 ROC-AUC: {train_auc:.6f}")

if __name__ == "__main__":
    main()