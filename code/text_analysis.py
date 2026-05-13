import pandas as pd
import numpy as np
import re
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# 移除NLTK依赖，使用内置的文本处理方法

# 数据清洗函数
def clean_text(text):
    # 移除HTML标签
    text = re.sub(r'<[^>]+>', '', text)
    # 移除非字母字符
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    # 转换为小写
    text = text.lower()
    # 简单分词
    words = text.split()
    # 移除停用词（使用内置列表）
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might', 'must'}
    words = [word for word in words if word not in stop_words]
    # 移除短词
    words = [word for word in words if len(word) > 2]
    return words

# 计算句子的平均embedding
def get_sentence_embedding(words, model, vector_size):
    embeddings = []
    for word in words:
        if word in model.wv:
            embeddings.append(model.wv[word])
    if not embeddings:
        return np.zeros(vector_size)
    return np.mean(embeddings, axis=0)

# 计算文本的统计特征
def get_text_features(text):
    # 情感词列表 - 更丰富
    positive_words = {'good', 'great', 'excellent', 'fantastic', 'amazing', 'wonderful', 'awesome', 'best', 'love', 'like', 'enjoy', 'perfect', 'brilliant', 'outstanding', 'superb', 'terrific', 'exceptional', 'marvelous', 'fabulous', 'splendid'}
    negative_words = {'bad', 'terrible', 'awful', 'horrible', 'disappointed', 'hate', 'worst', 'poor', 'boring', 'suck', 'dislike', 'awful', 'dreadful', 'pathetic', 'useless', 'terrible', 'horrendous', 'abysmal', 'miserable', 'horrid'}
    
    # 否定词列表
    negation_words = {'not', 'no', 'never', 'none', 'nobody', 'nothing', 'nowhere', 'neither', 'nor', 'hardly', 'scarcely', 'barely'}
    
    # 分词
    words = text.lower().split()
    
    # 计算特征
    word_count = len(words)
    positive_count = sum(1 for word in words if word in positive_words)
    negative_count = sum(1 for word in words if word in negative_words)
    negation_count = sum(1 for word in words if word in negation_words)
    
    # 计算情感比例
    positive_ratio = positive_count / word_count if word_count > 0 else 0
    negative_ratio = negative_count / word_count if word_count > 0 else 0
    negation_ratio = negation_count / word_count if word_count > 0 else 0
    
    # 计算句子数量
    sentence_count = text.count('.') + text.count('!') + text.count('?')
    
    # 计算平均词长
    avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0
    
    return [word_count, positive_count, negative_count, negation_count, positive_ratio, negative_ratio, negation_ratio, sentence_count, avg_word_length]

# 计算文本的n-gram特征
def get_ngram_features(text, n=2):
    words = text.lower().split()
    ngrams = []
    for i in range(len(words) - n + 1):
        ngram = ' '.join(words[i:i+n])
        ngrams.append(ngram)
    return ngrams

# 简单的词袋模型
def build_vocabulary(sentences, max_features=1000):
    word_counts = {}
    for sentence in sentences:
        for word in sentence:
            word_counts[word] = word_counts.get(word, 0) + 1
    
    # 按频率排序，取前max_features个
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:max_features]
    vocabulary = {word: i for i, (word, _) in enumerate(sorted_words)}
    return vocabulary

def get_bag_of_words(sentence, vocabulary):
    vector = np.zeros(len(vocabulary))
    for word in sentence:
        if word in vocabulary:
            vector[vocabulary[word]] += 1
    return vector

# 主函数
def main():
    # 读取数据
    print("读取数据...")
    train_data = pd.read_csv('word2vec-nlp-tutorial/labeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    test_data = pd.read_csv('word2vec-nlp-tutorial/testData.tsv', sep='\t', on_bad_lines='skip')
    unlabeled_data = pd.read_csv('word2vec-nlp-tutorial/unlabeledTrainData.tsv', sep='\t', on_bad_lines='skip')
    
    # 清洗数据
    print("清洗数据...")
    train_data['cleaned_review'] = train_data['review'].apply(clean_text)
    test_data['cleaned_review'] = test_data['review'].apply(clean_text)
    unlabeled_data['cleaned_review'] = unlabeled_data['review'].apply(clean_text)
    
    # 准备Word2Vec训练数据
    all_sentences = train_data['cleaned_review'].tolist() + unlabeled_data['cleaned_review'].tolist()
    
    # 训练Word2Vec模型
    print("训练Word2Vec模型...")
    vector_size = 200
    model = Word2Vec(
        sentences=all_sentences,
        vector_size=vector_size,
        window=10,
        min_count=3,
        workers=4,
        epochs=20,
        sg=1,
        negative=5
    )
    
    # 计算Word2Vec特征
    print("计算Word2Vec特征...")
    train_embeddings = np.array([get_sentence_embedding(words, model, vector_size) for words in train_data['cleaned_review']])
    test_embeddings = np.array([get_sentence_embedding(words, model, vector_size) for words in test_data['cleaned_review']])
    
    # 构建词汇表并计算词袋特征
    print("计算词袋特征...")
    vocabulary = build_vocabulary(all_sentences, max_features=1000)
    train_bow = np.array([get_bag_of_words(sentence, vocabulary) for sentence in train_data['cleaned_review']])
    test_bow = np.array([get_bag_of_words(sentence, vocabulary) for sentence in test_data['cleaned_review']])
    
    # 计算统计特征
    print("计算统计特征...")
    train_features = np.array([get_text_features(review) for review in train_data['review']])
    test_features = np.array([get_text_features(review) for review in test_data['review']])
    
    # 合并特征
    X_train = np.hstack([train_embeddings, train_bow, train_features])
    X_test = np.hstack([test_embeddings, test_bow, test_features])
    y_train = train_data['sentiment'].values
    
    # 特征标准化
    print("标准化特征...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 分割训练集和验证集
    X_train_split, X_val, y_train_split, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # 训练多个分类器
    print("训练集成模型...")
    
    # 逻辑回归
    lr_model = LogisticRegression(
        max_iter=3000, 
        random_state=42,
        C=1.5,
        solver='lbfgs',
        class_weight='balanced'
    )
    
    # 随机森林
    rf_model = RandomForestClassifier(
        n_estimators=200, 
        max_depth=20, 
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    # 梯度提升
    gb_model = GradientBoostingClassifier(
        n_estimators=150, 
        max_depth=5, 
        learning_rate=0.1, 
        random_state=42
    )
    
    # SVM
    svm_model = SVC(
        C=1.0, 
        kernel='rbf', 
        gamma='scale',
        probability=True, 
        random_state=42
    )
    
    # 集成学习
    ensemble_model = VotingClassifier(
        estimators=[
            ('lr', lr_model),
            ('rf', rf_model),
            ('gb', gb_model),
            ('svm', svm_model)
        ],
        voting='soft',  # 软投票
        weights=[1, 1, 1, 1]
    )
    
    # 训练集成模型
    ensemble_model.fit(X_train_split, y_train_split)
    
    # 验证模型
    print("验证模型...")
    y_pred = ensemble_model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"验证集准确率: {accuracy:.4f}")
    print("分类报告:")
    print(classification_report(y_val, y_pred))
    
    # 预测测试数据
    print("预测测试数据...")
    test_pred = ensemble_model.predict(X_test)
    
    # 生成提交文件
    print("生成提交文件...")
    submission = pd.DataFrame({
        'id': test_data['id'],
        'sentiment': test_pred
    })
    submission.to_csv('submission.csv', index=False)
    print("提交文件已生成: submission.csv")

if __name__ == "__main__":
    main()