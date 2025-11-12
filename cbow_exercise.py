"""
CBOW (Continuous Bag of Words) 演習用コード

このコードには穴埋め問題が含まれています。
TODO/EXERCISEと書かれた部分を実装してください。

演習の目的：
1. CBOWモデルの仕組みを理解する
2. PyTorchの基本的な使い方を学ぶ
3. ハイパーパラメータの影響を理解する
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
    # ==========================================
    # 【課題1】ハイパーパラメータの調整
    # ==========================================
    # 以下のパラメータを変更して、学習にどのような影響があるか確認してください
    # 各パラメータを変更したら、結果を記録しましょう

    # TODO: 異なる値を試してみましょう（例: 8, 16, 32, 64）
    EMBEDDING_DIM = 16      # 埋め込みベクトルの次元数

    # TODO: 異なる値を試してみましょう（例: 1, 2, 3）
    WINDOW_SIZE = 2         # コンテキストウィンドウサイズ

    # TODO: 異なる値を試してみましょう（例: 50, 100, 200）
    EPOCHS = 100            # 学習エポック数

    # TODO: 異なる値を試してみましょう（例: 16, 32, 64）
    BATCH_SIZE = 32         # バッチサイズ

    # TODO: 異なる値を試してみましょう（例: 0.001, 0.01, 0.1）
    LEARNING_RATE = 0.01    # 学習率

    SEED = 1
    DATA_REPEAT = 10

config = Config()

# 再現性のためのシード設定
torch.manual_seed(config.SEED)
np.random.seed(config.SEED)

# ==========================================
# 1. 人工データセット
# ==========================================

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

sentences = sentences * config.DATA_REPEAT

# ==========================================
# 2. 語彙の構築
# ==========================================

all_words = []
for sentence in sentences:
    all_words.extend(sentence.split())

vocab = sorted(list(set(all_words)))
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for i, w in enumerate(vocab)}

print(f"語彙サイズ: {len(vocab)}")
print(f"総単語数: {len(all_words)}")
print(f"文の数: {len(sentences)}")

word_freq = Counter(all_words)
print(f"\n最頻出単語 Top 5:")
for word, freq in word_freq.most_common(5):
    print(f"  {word}: {freq}回")

# ==========================================
# 【課題2】データセット作成の実装
# ==========================================

def create_cbow_dataset(sentences, word_to_idx, window_size):
    """
    センテンス境界を考慮してCBOWのデータセットを作成

    Args:
        sentences: 文のリスト
        word_to_idx: 単語→インデックスの辞書
        window_size: コンテキストウィンドウサイズ

    Returns:
        data: [(context_idxs, target_idx), ...] のリスト
    """
    data = []

    for sentence in sentences:
        words = sentence.split()

        # ==========================================
        # TODO: ここを実装してください
        # ==========================================
        # ヒント:
        # 1. 各文内でターゲット単語のインデックスiをループする
        #    範囲: window_size から len(words) - window_size まで
        # 2. 各ターゲット単語に対して、左右のコンテキスト単語を取得
        #    - 左側: words[i-1], words[i-2], ... (window_size個)
        #    - 右側: words[i+1], words[i+2], ... (window_size個)
        # 3. context_idxs と target_idx を作成してdataに追加

        for i in range(window_size, len(words) - window_size):
            context = []

            # TODO: 左側のコンテキスト単語を取得
            # for j in range(1, window_size + 1):
            #     context.append(words[___])

            # TODO: 右側のコンテキスト単語を取得
            # for j in range(1, window_size + 1):
            #     context.append(words[___])

            target = words[i]

            # TODO: 単語をインデックスに変換
            # context_idxs = [word_to_idx[w] for w in context]
            # target_idx = word_to_idx[target]

            # TODO: dataに追加
            # data.append((context_idxs, target_idx))

        # ==========================================
        # 以下は解答例（最初はコメントアウトしておく）
        # ==========================================
        # for i in range(window_size, len(words) - window_size):
        #     context = []
        #     for j in range(1, window_size + 1):
        #         context.append(words[i - j])
        #     for j in range(1, window_size + 1):
        #         context.append(words[i + j])
        #     target = words[i]
        #     context_idxs = [word_to_idx[w] for w in context]
        #     target_idx = word_to_idx[target]
        #     data.append((context_idxs, target_idx))

    return data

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

dataset = CBOWDataset(cbow_data)
dataloader = DataLoader(
    dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True
)

# ==========================================
# 【課題3】モデルの実装
# ==========================================

class CBOW(nn.Module):
    """CBOWモデル"""

    def __init__(self, vocab_size, embedding_dim):
        super(CBOW, self).__init__()

        # ==========================================
        # TODO: 埋め込み層を定義してください
        # ==========================================
        # ヒント: nn.Embedding(語彙数, 埋め込み次元数)
        self.embeddings = None  # TODO: ここを実装

        # ==========================================
        # TODO: 出力層を定義してください
        # ==========================================
        # ヒント: nn.Linear(入力次元, 出力次元)
        #         入力: embedding_dim, 出力: vocab_size
        self.linear = None  # TODO: ここを実装

        # 重みの初期化
        if self.embeddings is not None:
            nn.init.xavier_uniform_(self.embeddings.weight)
        if self.linear is not None:
            nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, context_idxs):
        """
        Args:
            context_idxs: (batch_size, context_size) のテンソル
        Returns:
            logits: (batch_size, vocab_size) のテンソル
        """
        # ==========================================
        # TODO: 順伝播を実装してください
        # ==========================================
        # ヒント:
        # 1. コンテキスト単語を埋め込みベクトルに変換
        #    embeds = self.embeddings(context_idxs)
        # 2. コンテキストベクトルの平均を計算
        #    context_vec = torch.mean(embeds, dim=1)
        # 3. 出力層で語彙全体のスコアを計算
        #    logits = self.linear(context_vec)

        # TODO: ここを実装
        embeds = None
        context_vec = None
        logits = None

        return logits

# ==========================================
# 6. モデル、オプティマイザ、損失関数の初期化
# ==========================================

model = CBOW(len(vocab), config.EMBEDDING_DIM)

# ==========================================
# TODO: オプティマイザを定義してください
# ==========================================
# ヒント: optim.Adam(model.parameters(), lr=学習率)
optimizer = None  # TODO: ここを実装

# ==========================================
# TODO: 損失関数を定義してください
# ==========================================
# ヒント: 多クラス分類には nn.CrossEntropyLoss() を使用
loss_function = None  # TODO: ここを実装

print(f"\n=== モデル情報 ===")
print(f"埋め込み次元: {config.EMBEDDING_DIM}")
print(f"語彙サイズ: {len(vocab)}")
print(f"総パラメータ数: {sum(p.numel() for p in model.parameters()):,}")

# ==========================================
# 【課題4】学習ループの実装
# ==========================================

print(f"\n=== 学習開始 ===")
print(f"エポック数: {config.EPOCHS}")
print(f"バッチサイズ: {config.BATCH_SIZE}")
print(f"学習率: {config.LEARNING_RATE}")

loss_history = []

for epoch in range(config.EPOCHS):
    total_loss = 0.0
    num_batches = 0

    model.train()

    for context_batch, target_batch in dataloader:
        # ==========================================
        # TODO: 学習ループを実装してください
        # ==========================================
        # ヒント:
        # 1. 勾配を初期化: optimizer.zero_grad()
        # 2. 順伝播: logits = model(context_batch)
        # 3. 損失計算: loss = loss_function(logits, target_batch)
        # 4. 逆伝播: loss.backward()
        # 5. パラメータ更新: optimizer.step()

        # TODO: ここを実装
        pass

        # total_loss += loss.item()
        # num_batches += 1

    # エポックごとの平均損失
    if num_batches > 0:
        avg_loss = total_loss / num_batches
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{config.EPOCHS}, Loss: {avg_loss:.4f}")

print("\n学習完了！")

# ==========================================
# 8. 学習曲線の可視化
# ==========================================

if len(loss_history) > 0:
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('exercise_loss_curve.png', dpi=150, bbox_inches='tight')
    print("\n学習曲線を 'exercise_loss_curve.png' に保存しました")
    plt.show()

# ==========================================
# 9. 埋め込みベクトルの可視化（PCA）
# ==========================================

model.eval()

trained_embeddings = model.embeddings.weight.detach().numpy()

# ==========================================
# 【課題5】PCAによる次元削減の実装
# ==========================================
# TODO: PCAを使って埋め込みを2次元に圧縮してください
# ヒント:
# 1. pca = PCA(n_components=2)
# 2. reduced_embeddings = pca.fit_transform(trained_embeddings)

pca = None  # TODO: ここを実装
reduced_embeddings = None  # TODO: ここを実装

if pca is not None and reduced_embeddings is not None:
    print(f"\nPCA説明分散比: {pca.explained_variance_ratio_}")
    print(f"累積説明分散比: {sum(pca.explained_variance_ratio_):.4f}")

    # 可視化
    plt.figure(figsize=(12, 10))

    for i, word in enumerate(vocab):
        x, y = reduced_embeddings[i]

        if word in ['dog', 'cat', 'horse']:
            color = 'red'
            marker = 'o'
        elif word in ['apple', 'banana', 'orange']:
            color = 'green'
            marker = 's'
        else:
            color = 'gray'
            marker = '^'

        plt.scatter(x, y, c=color, marker=marker, s=150, alpha=0.7, edgecolors='black', linewidth=1.5)
        plt.annotate(word, (x, y), xytext=(5, 5), textcoords='offset points',
                     fontsize=11, fontweight='bold')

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
    plt.savefig('exercise_word_embeddings_pca.png', dpi=150, bbox_inches='tight')
    print("埋め込みベクトルの可視化を 'exercise_word_embeddings_pca.png' に保存しました")
    plt.show()

# ==========================================
# 【課題6】コサイン類似度の実装
# ==========================================

def get_cosine_similarity(word1, word2, model, word_to_idx):
    """
    2単語間のコサイン類似度を計算

    Args:
        word1, word2: 比較する単語
        model: 学習済みモデル
        word_to_idx: 単語→インデックスの辞書

    Returns:
        similarity: コサイン類似度 (-1 ~ 1)
    """
    # ==========================================
    # TODO: コサイン類似度を計算してください
    # ==========================================
    # ヒント:
    # 1. 単語をインデックスに変換
    # 2. 埋め込みベクトルを取得: model.embeddings.weight[idx]
    # 3. コサイン類似度を計算: torch.nn.functional.cosine_similarity()

    # TODO: ここを実装
    idx1 = word_to_idx[word1]
    idx2 = word_to_idx[word2]

    vec1 = None  # TODO
    vec2 = None  # TODO

    similarity = None  # TODO

    return similarity if similarity is not None else 0.0

def get_most_similar_words(word, model, word_to_idx, idx_to_word, top_k=5):
    """指定した単語に最も類似した単語を返す"""
    if word not in word_to_idx:
        return []

    word_idx = word_to_idx[word]
    word_vec = model.embeddings.weight[word_idx]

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

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]

print("\n" + "="*50)
print("=== コサイン類似度の評価 ===")
print("="*50)

print("\n【カテゴリ内の類似度】（高いほど良い）")
print(f"  dog <-> cat:      {get_cosine_similarity('dog', 'cat', model, word_to_idx):.4f}")
print(f"  dog <-> horse:    {get_cosine_similarity('dog', 'horse', model, word_to_idx):.4f}")
print(f"  cat <-> horse:    {get_cosine_similarity('cat', 'horse', model, word_to_idx):.4f}")
print(f"  apple <-> banana: {get_cosine_similarity('apple', 'banana', model, word_to_idx):.4f}")
print(f"  apple <-> orange: {get_cosine_similarity('apple', 'orange', model, word_to_idx):.4f}")

print("\n【カテゴリ間の類似度】（低いほど良い）")
print(f"  dog <-> apple:    {get_cosine_similarity('dog', 'apple', model, word_to_idx):.4f}")
print(f"  cat <-> banana:   {get_cosine_similarity('cat', 'banana', model, word_to_idx):.4f}")
print(f"  horse <-> orange: {get_cosine_similarity('horse', 'orange', model, word_to_idx):.4f}")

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
# 【課題7】実験レポート
# ==========================================
print("\n" + "="*50)
print("実験レポートを作成しましょう！")
print("="*50)
print("""
以下の項目について、実験結果をまとめてください：

1. 使用したハイパーパラメータ
   - EMBEDDING_DIM: {dim}
   - WINDOW_SIZE: {window}
   - EPOCHS: {epochs}
   - BATCH_SIZE: {batch}
   - LEARNING_RATE: {lr}

2. 学習結果
   - 最終的な損失値: ___
   - 学習曲線の傾向: ___

3. 埋め込みベクトルの評価
   - 動物グループ内の平均類似度: ___
   - 果物グループ内の平均類似度: ___
   - グループ間の平均類似度: ___

4. PCA可視化の観察
   - 動物と果物は分離されていますか？: ___
   - どのような傾向が見られますか？: ___

5. パラメータ変更の実験
   - どのパラメータを変更しましたか？: ___
   - 結果はどう変わりましたか？: ___
   - なぜそのような変化が起きたと考えますか？: ___
""".format(
    dim=config.EMBEDDING_DIM,
    window=config.WINDOW_SIZE,
    epochs=config.EPOCHS,
    batch=config.BATCH_SIZE,
    lr=config.LEARNING_RATE
))
print("="*50)
