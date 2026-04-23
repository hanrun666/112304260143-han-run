import pandas as pd
import numpy as np
import re
from bs4 import BeautifulSoup
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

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

# 分词函数
def tokenize(text):
    return text.split()

# 计算句子的平均词向量
def get_doc_embedding(words, model, vector_size):
    embeddings = []
    for word in words:
        if word in model.wv:
            embeddings.append(model.wv[word])
    if not embeddings:
        return np.zeros(vector_size)
    # 文档向量表示：对文档内词向量取平均（average pooling）
    return np.mean(embeddings, axis=0)

# 主函数
def main():
    # 1. 从Kaggle下载并解压数据（已在本地）
    print("=" * 60)
    print("实验流程")
    print("=" * 60)
    print("\n步骤1: 读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    unlabeled_data = pd.read_csv('word2vec-nlp-tutorial/unlabeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    print(f"训练集大小: {len(train_data)}")
    print(f"测试集大小: {len(test_data)}")
    print(f"未标记数据集大小: {len(unlabeled_data)}")
    
    # 2. 文本预处理
    print("\n步骤2: 文本预处理...")
    print("  - 使用BeautifulSoup去除HTML标签")
    print("  - 将非字母字符替换为空格（仅保留A-Z/a-z）")
    print("  - 统一转小写并合并多余空白")
    
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    unlabeled_data['cleaned_review'] = unlabeled_data['review'].apply(clean_text)
    
    # 分词
    train_data['tokenized_review'] = train_data['cleaned_review'].apply(tokenize)
    test_data['tokenized_review'] = test_data['cleaned_review'].apply(tokenize)
    unlabeled_data['tokenized_review'] = unlabeled_data['cleaned_review'].apply(tokenize)
    
    # 3. 训练Word2Vec模型
    print("\n步骤3: 训练Word2Vec模型...")
    all_sentences = (train_data['tokenized_review'].tolist() + 
                    unlabeled_data['tokenized_review'].tolist() + 
                    test_data['tokenized_review'].tolist())
    
    vector_size = 300
    print(f"  - 词向量维度: {vector_size}")
    print(f"  - 训练语料大小: {len(all_sentences)}")
    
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
    print(f"  - 词汇表大小: {len(model.wv)}")
    
    # 4. 将每条文本表示为平均词向量
    print("\n步骤4: 计算文档平均词向量（average pooling）...")
    X_train = np.array([get_doc_embedding(words, model, vector_size) for words in train_data['tokenized_review']])
    X_test = np.array([get_doc_embedding(words, model, vector_size) for words in test_data['tokenized_review']])
    y_train = train_data['sentiment'].values
    
    print(f"  - 训练特征维度: {X_train.shape}")
    print(f"  - 测试特征维度: {X_test.shape}")
    
    # 标准化
    print("\n步骤5: 特征标准化...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 6. 使用分层5折交叉验证评估分类器
    print("\n步骤6: 使用分层5折交叉验证评估逻辑回归模型...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # 逻辑回归分类器
    clf = LogisticRegression(C=2.0, max_iter=2000, random_state=42)
    
    print("\n评估 Word2Vec平均向量 + 逻辑回归(C=2.0)...")
    scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring='roc_auc')
    print(f"  ROC-AUC 分数: {scores}")
    print(f"  平均 ROC-AUC: {np.mean(scores):.6f} (±{np.std(scores):.6f})")
    
    # 7. 在全训练集上训练最终模型
    print("\n步骤7: 在全训练集上训练最终模型...")
    final_model = LogisticRegression(C=2.0, max_iter=2000, random_state=42)
    final_model.fit(X_train, y_train)
    
    # 8. 在测试集上预测并生成submission文件
    print("\n步骤8: 在测试集上预测并生成submission文件...")
    test_pred = final_model.predict(X_test)
    
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('word2vec_logistic_submission.csv', index=False)
    print("  submission文件已生成: word2vec_logistic_submission.csv")
    
    # 验证模型在训练集上的表现
    train_pred = final_model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, train_pred)
    print(f"\n训练集 ROC-AUC: {train_auc:.6f}")
    
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    print("文本预处理: BeautifulSoup去HTML + 非字母转空格 + 转小写 + 合并空白")
    print("特征表示: Word2Vec平均向量 (dimension=300, average pooling)")
    print("分类模型: 逻辑回归 (C=2.0)")
    print(f"5折交叉验证 ROC-AUC: {np.mean(scores):.6f} (±{np.std(scores):.6f})")
    print("=" * 60)

if __name__ == "__main__":
    main()