"""
CBOW (Continuous Bag of Words) 改良版
主な改善点：
1. センテンス境界を考慮したコンテキストウィンドウ
2. DataLoaderを使った効率的なバッチ処理
3. 学習曲線の可視化
4. より詳細な評価指標
5. 設定の一元管理
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from collections import Counter

# ==========================================
# 設定
# ==========================================
class Config:
    # ハイパーパラメータ
    EMBEDDING_DIM = 16      # 埋め込みベクトルの次元数
    WINDOW_SIZE = 2         # コンテキストウィンドウサイズ
    EPOCHS = 100            # 学習エポック数
    BATCH_SIZE = 32         # バッチサイズ
    LEARNING_RATE = 0.01    # 学習率（0.09から調整）

    # 再現性のためのシード
    SEED = 1

    # データ増幅倍率
    DATA_REPEAT = 10

config = Config()

# 再現性のためのシード設定
torch.manual_seed(config.SEED)
np.random.seed(config.SEED)

# ==========================================
# 1. 人工データセット
# ==========================================

# 文のリスト（センテンス境界を保持）
sentences = [
    # --- 動物グループ ---
    "dog is an animal that runs fast",
    "cat is an animal that runs fast",
    "horse is an animal that runs fast",
    "dog is strong and loyal",
    "cat is strong and independent",
    "horse is strong and fast",
    "the dog likes to play outside",
    "the cat likes to play outside",
    "the horse likes to play outside",

    # --- 果物グループ ---
    "apple is a fruit that tastes sweet",
    "banana is a fruit that tastes sweet",
    "orange is a fruit that tastes sweet",
    "apple is fresh and healthy",
    "banana is fresh and healthy",
    "orange is fresh and healthy",
    "people eat apple for breakfast",
    "people eat banana for breakfast",
    "people eat orange for breakfast",
]

# データを増幅
sentences = sentences * config.DATA_REPEAT

# ==========================================
# 2. 語彙の構築
# ==========================================

# 全単語を抽出
all_words = []
for sentence in sentences:
    all_words.extend(sentence.split())

# 語彙の作成
vocab = sorted(list(set(all_words)))
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for i, w in enumerate(vocab)}

print(f"語彙サイズ: {len(vocab)}")
print(f"総単語数: {len(all_words)}")
print(f"文の数: {len(sentences)}")

# 単語頻度の確認
word_freq = Counter(all_words)
print(f"\n最頻出単語 Top 5:")
for word, freq in word_freq.most_common(5):
    print(f"  {word}: {freq}回")

# ==========================================
# 3. データセット作成（センテンス境界を考慮）
# ==========================================

def create_cbow_dataset(sentences, word_to_idx, window_size):
    """
    センテンス境界を考慮してCBOWのデータセットを作成
    """
    data = []

    for sentence in sentences:
        words = sentence.split()

        # 各文内でコンテキストとターゲットのペアを作成
        for i in range(window_size, len(words) - window_size):
            context = []

            # 左側のコンテキスト
            for j in range(1, window_size + 1):
                context.append(words[i - j])

            # 右側のコンテキスト
            for j in range(1, window_size + 1):
                context.append(words[i + j])

            target = words[i]

            # インデックスに変換
            context_idxs = [word_to_idx[w] for w in context]
            target_idx = word_to_idx[target]

            data.append((context_idxs, target_idx))

    return data

# データセット作成
cbow_data = create_cbow_dataset(sentences, word_to_idx, config.WINDOW_SIZE)
print(f"\n学習データ数: {len(cbow_data)}")
print(f"コンテキストサイズ: {config.WINDOW_SIZE * 2}単語")

# ==========================================
# 4. PyTorch Dataset & DataLoader
# ==========================================

class CBOWDataset(Dataset):
    """CBOW用のPyTorchデータセット"""

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        context_idxs, target_idx = self.data[idx]
        return (
            torch.tensor(context_idxs, dtype=torch.long),
            torch.tensor(target_idx, dtype=torch.long)
        )

# データセットとローダーの作成
dataset = CBOWDataset(cbow_data)
dataloader = DataLoader(
    dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True  # データをシャッフル
)

# ==========================================
# 5. モデル定義
# ==========================================

class CBOW(nn.Module):
    """改良版CBOWモデル"""

    def __init__(self, vocab_size, embedding_dim):
        super(CBOW, self).__init__()
        # 埋め込み層
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        # 出力層
        self.linear = nn.Linear(embedding_dim, vocab_size)

        # 重みの初期化（Xavier初期化）
        nn.init.xavier_uniform_(self.embeddings.weight)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, context_idxs):
        """
        Args:
            context_idxs: (batch_size, context_size) のテンソル
        Returns:
            logits: (batch_size, vocab_size) のテンソル
        """
        # コンテキスト単語を埋め込みベクトルに変換
        embeds = self.embeddings(context_idxs)  # (batch_size, context_size, embedding_dim)

        # コンテキストベクトルの平均を計算
        context_vec = torch.mean(embeds, dim=1)  # (batch_size, embedding_dim)

        # 出力層
        logits = self.linear(context_vec)  # (batch_size, vocab_size)

        return logits

# ==========================================
# 6. モデル、オプティマイザ、損失関数の初期化
# ==========================================

model = CBOW(len(vocab), config.EMBEDDING_DIM)
optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
loss_function = nn.CrossEntropyLoss()

print(f"\n=== モデル情報 ===")
print(f"埋め込み次元: {config.EMBEDDING_DIM}")
print(f"語彙サイズ: {len(vocab)}")
print(f"総パラメータ数: {sum(p.numel() for p in model.parameters()):,}")

# ==========================================
# 7. 学習ループ
# ==========================================

print(f"\n=== 学習開始 ===")
print(f"エポック数: {config.EPOCHS}")
print(f"バッチサイズ: {config.BATCH_SIZE}")
print(f"学習率: {config.LEARNING_RATE}")

loss_history = []  # 損失履歴を記録

for epoch in range(config.EPOCHS):
    total_loss = 0.0
    num_batches = 0

    model.train()  # 学習モードに設定

    for context_batch, target_batch in dataloader:
        # 勾配を初期化
        optimizer.zero_grad()

        # 順伝播
        logits = model(context_batch)

        # 損失計算
        loss = loss_function(logits, target_batch)

        # 逆伝播
        loss.backward()

        # パラメータ更新
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    # エポックごとの平均損失
    avg_loss = total_loss / num_batches
    loss_history.append(avg_loss)

    # 進捗表示
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d}/{config.EPOCHS}, Loss: {avg_loss:.4f}")

print("\n学習完了！")

# ==========================================
# 8. 学習曲線の可視化
# ==========================================

plt.figure(figsize=(10, 5))
plt.plot(loss_history, linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
print("\n学習曲線を 'loss_curve.png' に保存しました")
plt.show()

# ==========================================
# 9. 埋め込みベクトルの可視化（PCA）
# ==========================================

model.eval()  # 評価モードに設定

# 学習済み埋め込みを取得
trained_embeddings = model.embeddings.weight.detach().numpy()

# PCAで2次元に圧縮
pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(trained_embeddings)

print(f"\nPCA説明分散比: {pca.explained_variance_ratio_}")
print(f"累積説明分散比: {sum(pca.explained_variance_ratio_):.4f}")

# 可視化
plt.figure(figsize=(12, 10))

for i, word in enumerate(vocab):
    x, y = reduced_embeddings[i]

    # カテゴリごとに色分け
    if word in ['dog', 'cat', 'horse']:
        color = 'red'
        marker = 'o'
        label = 'Animals'
    elif word in ['apple', 'banana', 'orange']:
        color = 'green'
        marker = 's'
        label = 'Fruits'
    else:
        color = 'gray'
        marker = '^'
        label = 'Others'

    plt.scatter(x, y, c=color, marker=marker, s=150, alpha=0.7, edgecolors='black', linewidth=1.5)
    plt.annotate(word, (x, y), xytext=(5, 5), textcoords='offset points',
                 fontsize=11, fontweight='bold')

# 凡例（重複を避ける）
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Animals'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='green', markersize=10, label='Fruits'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=10, label='Others')
]
plt.legend(handles=legend_elements, loc='best', fontsize=11)

plt.title("Word Embeddings Visualization (PCA)", fontsize=14, fontweight='bold')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.4)
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
plt.axvline(0, color='black', linestyle='--', linewidth=0.8)
plt.tight_layout()
plt.savefig('word_embeddings_pca.png', dpi=150, bbox_inches='tight')
print("埋め込みベクトルの可視化を 'word_embeddings_pca.png' に保存しました")
plt.show()

# ==========================================
# 10. 評価：コサイン類似度
# ==========================================

def get_cosine_similarity(word1, word2, model, word_to_idx):
    """2単語間のコサイン類似度を計算"""
    idx1 = word_to_idx[word1]
    idx2 = word_to_idx[word2]

    vec1 = model.embeddings.weight[idx1]
    vec2 = model.embeddings.weight[idx2]

    similarity = torch.nn.functional.cosine_similarity(
        vec1.unsqueeze(0),
        vec2.unsqueeze(0)
    ).item()

    return similarity

def get_most_similar_words(word, model, word_to_idx, idx_to_word, top_k=5):
    """指定した単語に最も類似した単語を返す"""
    if word not in word_to_idx:
        return []

    word_idx = word_to_idx[word]
    word_vec = model.embeddings.weight[word_idx]

    # 全単語との類似度を計算
    similarities = []
    for idx, other_word in idx_to_word.items():
        if other_word == word:
            continue

        other_vec = model.embeddings.weight[idx]
        sim = torch.nn.functional.cosine_similarity(
            word_vec.unsqueeze(0),
            other_vec.unsqueeze(0)
        ).item()

        similarities.append((other_word, sim))

    # 類似度順にソート
    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_k]

print("\n" + "="*50)
print("=== コサイン類似度の評価 ===")
print("="*50)

# カテゴリ内の類似度
print("\n【カテゴリ内の類似度】（高いほど良い）")
print(f"  dog <-> cat:      {get_cosine_similarity('dog', 'cat', model, word_to_idx):.4f}")
print(f"  dog <-> horse:    {get_cosine_similarity('dog', 'horse', model, word_to_idx):.4f}")
print(f"  cat <-> horse:    {get_cosine_similarity('cat', 'horse', model, word_to_idx):.4f}")
print(f"  apple <-> banana: {get_cosine_similarity('apple', 'banana', model, word_to_idx):.4f}")
print(f"  apple <-> orange: {get_cosine_similarity('apple', 'orange', model, word_to_idx):.4f}")

# カテゴリ間の類似度
print("\n【カテゴリ間の類似度】（低いほど良い）")
print(f"  dog <-> apple:    {get_cosine_similarity('dog', 'apple', model, word_to_idx):.4f}")
print(f"  cat <-> banana:   {get_cosine_similarity('cat', 'banana', model, word_to_idx):.4f}")
print(f"  horse <-> orange: {get_cosine_similarity('horse', 'orange', model, word_to_idx):.4f}")

# 機能語との類似度
print("\n【機能語との類似度】（参考）")
print(f"  dog <-> is:       {get_cosine_similarity('dog', 'is', model, word_to_idx):.4f}")
print(f"  apple <-> is:     {get_cosine_similarity('apple', 'is', model, word_to_idx):.4f}")

# トップK類似語の表示
print("\n" + "="*50)
print("=== 最も類似した単語（Top 5）===")
print("="*50)

test_words = ['dog', 'cat', 'apple', 'banana']
for word in test_words:
    print(f"\n'{word}' に最も類似した単語:")
    similar_words = get_most_similar_words(word, model, word_to_idx, idx_to_word, top_k=5)
    for i, (sim_word, sim_score) in enumerate(similar_words, 1):
        print(f"  {i}. {sim_word:12s} (類似度: {sim_score:.4f})")

# ==========================================
# 11. 埋め込みベクトルの保存（オプション）
# ==========================================

print("\n" + "="*50)
# 埋め込みを保存
torch.save({
    'embeddings': model.embeddings.weight.detach(),
    'word_to_idx': word_to_idx,
    'idx_to_word': idx_to_word,
    'config': {
        'embedding_dim': config.EMBEDDING_DIM,
        'vocab_size': len(vocab),
        'window_size': config.WINDOW_SIZE,
    }
}, 'cbow_embeddings.pt')

print("学習済み埋め込みを 'cbow_embeddings.pt' に保存しました")
print("="*50)
