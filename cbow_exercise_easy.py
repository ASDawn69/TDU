"""
CBOW (Continuous Bag of Words) 演習用コード - 初学者向け

このコードには1ワード単位の穴埋め問題が含まれています。
_____（アンダースコア）の部分を埋めてください。

【穴埋めのヒント】
- 各問題の横にヒントがコメントで書かれています
- 選択肢も用意されているので、参考にしてください
- わからない場合は、EXERCISE_README.md を参照してください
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

    EMBEDDING_DIM = 16      # 埋め込みベクトルの次元数（試す値: 8, 16, 32, 64）
    WINDOW_SIZE = 2         # コンテキストウィンドウサイズ（試す値: 1, 2, 3）
    EPOCHS = 100            # 学習エポック数（試す値: 50, 100, 200）
    BATCH_SIZE = 32         # バッチサイズ（試す値: 16, 32, 64）
    LEARNING_RATE = 0.01    # 学習率（試す値: 0.001, 0.01, 0.1）

    SEED = 1
    DATA_REPEAT = 10

config = Config()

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
# 【課題2】データセット作成の穴埋め
# ==========================================

def create_cbow_dataset(sentences, word_to_idx, window_size):
    """
    センテンス境界を考慮してCBOWのデータセットを作成
    """
    data = []

    for sentence in sentences:
        words = sentence.split()

        # 文の中でターゲット単語をループ
        # 問題: range()の終了位置を埋めてください
        # ヒント: ウィンドウサイズ分、端を避ける必要があります
        for i in range(window_size, len(words) - _____):  # 【穴埋め1】答え: window_size
            context = []

            # 左側のコンテキスト単語を取得
            # 問題: range()の終了位置を埋めてください
            for j in range(1, _____ + 1):  # 【穴埋め2】答え: window_size
                context.append(words[i - j])  # i の左側

            # 右側のコンテキスト単語を取得
            # 問題: range()の終了位置を埋めてください
            for j in range(1, _____ + 1):  # 【穴埋め3】答え: window_size
                context.append(words[i + j])  # i の右側

            target = words[i]

            # 単語をインデックスに変換
            # 問題: word_to_idxを使って単語をインデックスに変換してください
            context_idxs = [_____[w] for w in context]  # 【穴埋め4】答え: word_to_idx
            target_idx = _____[target]  # 【穴埋め5】答え: word_to_idx

            data.append((context_idxs, target_idx))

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
# 【課題3】モデルの穴埋め
# ==========================================

class CBOW(nn.Module):
    """CBOWモデル"""

    def __init__(self, vocab_size, embedding_dim):
        super(CBOW, self).__init__()

        # 埋め込み層の定義
        # 問題: nn._____ を埋めてください
        # ヒント: 埋め込み層は「Embedding」です
        # 選択肢: [Linear, Embedding, Conv2d, LSTM]
        self.embeddings = nn._____(vocab_size, embedding_dim)  # 【穴埋め6】答え: Embedding

        # 出力層の定義
        # 問題: nn._____ を埋めてください
        # ヒント: 全結合層は「Linear」です
        # 選択肢: [Linear, Embedding, Conv2d, Softmax]
        self.linear = nn._____(embedding_dim, vocab_size)  # 【穴埋め7】答え: Linear

        # 重みの初期化
        nn.init.xavier_uniform_(self.embeddings.weight)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, context_idxs):
        """
        順伝播の計算
        Args:
            context_idxs: (batch_size, context_size) のテンソル
        Returns:
            logits: (batch_size, vocab_size) のテンソル
        """
        # 1. コンテキスト単語を埋め込みベクトルに変換
        # 問題: 埋め込み層の名前を埋めてください
        # ヒント: __init__で定義した self.embeddings を使います
        embeds = self._____(context_idxs)  # 【穴埋め8】答え: embeddings
        # 結果のshape: (batch_size, context_size, embedding_dim)

        # 2. コンテキストベクトルの平均を計算
        # 問題: torch._____ を埋めてください
        # ヒント: 平均を取る関数は「mean」です
        # 選択肢: [sum, mean, max, min]
        context_vec = torch._____(embeds, dim=1)  # 【穴埋め9】答え: mean
        # 結果のshape: (batch_size, embedding_dim)

        # 3. 出力層で語彙全体のスコアを計算
        # 問題: 出力層の名前を埋めてください
        # ヒント: __init__で定義した self.linear を使います
        logits = self._____(context_vec)  # 【穴埋め10】答え: linear
        # 結果のshape: (batch_size, vocab_size)

        return logits

# ==========================================
# 6. モデル、オプティマイザ、損失関数の初期化
# ==========================================

model = CBOW(len(vocab), config.EMBEDDING_DIM)

# オプティマイザの定義
# 問題: optim._____ を埋めてください
# ヒント: Adamオプティマイザを使います
# 選択肢: [SGD, Adam, RMSprop, Adagrad]
optimizer = optim._____(model.parameters(), lr=config.LEARNING_RATE)  # 【穴埋め11】答え: Adam

# 損失関数の定義
# 問題: nn._____ を埋めてください
# ヒント: 多クラス分類には「CrossEntropyLoss」を使います
# 選択肢: [MSELoss, CrossEntropyLoss, BCELoss, L1Loss]
loss_function = nn._____()  # 【穴埋め12】答え: CrossEntropyLoss

print(f"\n=== モデル情報 ===")
print(f"埋め込み次元: {config.EMBEDDING_DIM}")
print(f"語彙サイズ: {len(vocab)}")
print(f"総パラメータ数: {sum(p.numel() for p in model.parameters()):,}")

# ==========================================
# 【課題4】学習ループの穴埋め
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
        # ステップ1: 勾配を初期化
        # 問題: optimizer._____ を埋めてください
        # ヒント: 勾配をゼロにする関数は「zero_grad」です
        optimizer._____()  # 【穴埋め13】答え: zero_grad

        # ステップ2: 順伝播
        # 問題: モデル名を埋めてください
        logits = _____(context_batch)  # 【穴埋め14】答え: model

        # ステップ3: 損失計算
        # 問題: 損失関数名を埋めてください
        loss = _____(logits, target_batch)  # 【穴埋め15】答え: loss_function

        # ステップ4: 逆伝播
        # 問題: loss._____ を埋めてください
        # ヒント: 逆伝播を行う関数は「backward」です
        loss._____()  # 【穴埋め16】答え: backward

        # ステップ5: パラメータ更新
        # 問題: optimizer._____ を埋めてください
        # ヒント: パラメータを更新する関数は「step」です
        optimizer._____()  # 【穴埋め17】答え: step

        total_loss += loss.item()
        num_batches += 1

    # エポックごとの平均損失
    avg_loss = total_loss / num_batches
    loss_history.append(avg_loss)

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
plt.savefig('exercise_loss_curve.png', dpi=150, bbox_inches='tight')
print("\n学習曲線を 'exercise_loss_curve.png' に保存しました")
plt.show()

# ==========================================
# 【課題5】PCAによる次元削減の穴埋め
# ==========================================

model.eval()

trained_embeddings = model.embeddings.weight.detach().numpy()

# PCAで2次元に圧縮
# 問題: PCA(n_components=_____) を埋めてください
# ヒント: 2次元に圧縮したいので「2」を入れます
pca = PCA(n_components=_____)  # 【穴埋め18】答え: 2

# 問題: pca._____ を埋めてください
# ヒント: データを変換する関数は「fit_transform」です
# 選択肢: [fit, transform, fit_transform, predict]
reduced_embeddings = pca._____(trained_embeddings)  # 【穴埋め19】答え: fit_transform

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
# 【課題6】コサイン類似度の穴埋め
# ==========================================

def get_cosine_similarity(word1, word2, model, word_to_idx):
    """2単語間のコサイン類似度を計算"""
    # 単語をインデックスに変換
    idx1 = word_to_idx[word1]
    idx2 = word_to_idx[word2]

    # 埋め込みベクトルを取得
    # 問題: model._____.weight を埋めてください
    # ヒント: 埋め込み層の名前は「embeddings」です
    vec1 = model._____.weight[idx1]  # 【穴埋め20】答え: embeddings
    vec2 = model._____.weight[idx2]  # 【穴埋め21】答え: embeddings

    # コサイン類似度を計算
    # 問題: torch.nn.functional._____ を埋めてください
    # ヒント: コサイン類似度の関数は「cosine_similarity」です
    similarity = torch.nn.functional._____(  # 【穴埋め22】答え: cosine_similarity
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

    # 問題: 降順にソートするために reverse=_____ を埋めてください
    # ヒント: 大きい順にしたいので「True」です
    similarities.sort(key=lambda x: x[1], reverse=_____)  # 【穴埋め23】答え: True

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
   - 最終的な損失値: {loss:.4f}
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
    lr=config.LEARNING_RATE,
    loss=loss_history[-1] if loss_history else 0.0
))
print("="*50)

print("\n" + "="*50)
print("🎉 演習完了！お疲れ様でした！")
print("="*50)
print("""
【完成したかチェック】
✓ 全ての穴埋め（23箇所）を埋めましたか？
✓ プログラムはエラーなく実行できましたか？
✓ 学習曲線のグラフが生成されましたか？
✓ PCA可視化のグラフが生成されましたか？
✓ 類似度が妥当な値になっていますか？

【次のステップ】
1. パラメータを変更して実験してみましょう
2. experiment_template.md に結果を記録しましょう
3. なぜそうなったかを考察しましょう
""")
