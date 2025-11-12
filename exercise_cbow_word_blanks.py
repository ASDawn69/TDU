"""
CBOW (Continuous Bag of Words) 演習用コード - 解答版

このコードには1ワード単位の穴埋め問題が含まれています。
_____（アンダースコア）の部分を埋めてください。

- 各問題の横にヒントがコメントで書かれています
- 選択肢も用意されているので、参考にしてください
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
    """
    CBOWモデルの設定を管理するクラス

    ハイパーパラメータ（学習の性能を調整するパラメータ）を
    一箇所にまとめて管理することで、実験時の変更が容易になります。
    """

    # ハイパーパラメータ
    EMBEDDING_DIM = 16      # 埋め込みベクトルの次元数（各単語を16次元のベクトルで表現）
    WINDOW_SIZE = 2         # コンテキストウィンドウサイズ（前後2単語ずつを見る）
    EPOCHS = 100            # 学習エポック数（全データを100回繰り返し学習）
    BATCH_SIZE = 32         # バッチサイズ（一度に32個のデータをまとめて処理）
    LEARNING_RATE = 0.01    # 学習率（重みの更新幅を制御）

    SEED = 1                # 乱数シード（再現性のため固定）
    DATA_REPEAT = 10        # データセットを増強（学習データを10回繰り返す）

config = Config()

# 乱数シードを固定して、実験の再現性を確保
torch.manual_seed(config.SEED)
np.random.seed(config.SEED)

# ==========================================
# 人工データセット
# ==========================================

sentences = [
    # --- 動物グループ ---
    # 動物に関する文章を複数用意し、類似した文脈で使われる単語が
    # 類似したベクトル表現を獲得することを期待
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
    # 果物に関する文章も同様に用意
    # 動物と果物は異なる文脈で使われるため、異なるベクトル表現になることを期待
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

# データを増強（同じ文章を繰り返すことで学習データ数を増やす）
sentences = sentences * config.DATA_REPEAT

# ==========================================
# 語彙の構築
# ==========================================

# すべての単語を抽出
all_words = []
for sentence in sentences:
    all_words.extend(sentence.split())

# 重複を削除して語彙（ユニークな単語のリスト）を作成
vocab = sorted(list(set(all_words)))

# 単語とインデックスの対応付け（双方向の辞書を作成）
word_to_idx = {w: i for i, w in enumerate(vocab)}  # 単語 → インデックス
idx_to_word = {i: w for i, w in enumerate(vocab)}  # インデックス → 単語

print(f"語彙サイズ: {len(vocab)}")
print(f"総単語数: {len(all_words)}")
print(f"文の数: {len(sentences)}")

# 単語の出現頻度をカウント
word_freq = Counter(all_words)
print(f"\n最頻出単語 Top 5:")
for word, freq in word_freq.most_common(5):
    print(f"  {word}: {freq}回")

# ==========================================
# データセット作成
# ==========================================

def create_cbow_dataset(sentences, word_to_idx, window_size):
    """
    CBOWモデルの学習データセットを作成する関数

    CBOWでは、周辺の単語（コンテキスト）から中心の単語（ターゲット）を予測します。
    例: "cat is an animal" で window_size=2 の場合
        コンテキスト: ["cat", "is", "animal", "that"]
        ターゲット: "an"

    Args:
        sentences: 文章のリスト
        word_to_idx: 単語からインデックスへの辞書
        window_size: コンテキストウィンドウサイズ（前後何単語を見るか）

    Returns:
        data: (コンテキストのインデックスリスト, ターゲットのインデックス) のリスト
    """
    data = []

    # 文章の境界を考慮してデータセットを作成
    for sentence in sentences:
        words = sentence.split()

        # 文の中でターゲット単語をループ
        # window_sizeだけ端を避ける（コンテキストが取れない位置を除外）
        # 【穴埋め1】: 解答 = window_size
        # 理由: 右側にもwindow_size分のコンテキストが必要なため
        for i in range(window_size, len(words) - window_size):
            context = []

            # 左側のコンテキスト単語を取得
            # 【穴埋め2】: 解答 = window_size
            # 理由: 左側にwindow_size個の単語を取得
            # 例: window_size=2 なら、i-2, i-1 の2単語
            for j in range(1, window_size + 1):
                context.append(words[i - j])  # i の左側

            # 右側のコンテキスト単語を取得
            # 【穴埋め3】: 解答 = window_size
            # 理由: 右側にもwindow_size個の単語を取得
            # 例: window_size=2 なら、i+1, i+2 の2単語
            for j in range(1, window_size + 1):
                context.append(words[i + j])  # i の右側

            # ターゲット単語（予測したい中心の単語）
            target = words[i]

            # 単語をインデックスに変換（ニューラルネットワークは数値しか扱えない）
            context_idxs = [word_to_idx[w] for w in context]
            target_idx = word_to_idx[target]

            data.append((context_idxs, target_idx))

    return data

cbow_data = create_cbow_dataset(sentences, word_to_idx, config.WINDOW_SIZE)
print(f"\n学習データ数: {len(cbow_data)}")
print(f"コンテキストサイズ: {config.WINDOW_SIZE * 2}単語")

# ==========================================
# PyTorch Dataset & DataLoader
# ==========================================

class CBOWDataset(Dataset):
    """
    CBOW用のPyTorchデータセット

    PyTorchのDatasetクラスを継承して、データを効率的に読み込むための
    クラスを定義します。DataLoaderと組み合わせることで、バッチ処理や
    シャッフルなどが自動的に行われます。
    """

    def __init__(self, data):
        """
        Args:
            data: (コンテキスト, ターゲット) のタプルのリスト
        """
        self.data = data

    def __len__(self):
        """データセットのサイズを返す"""
        return len(self.data)

    def __getitem__(self, idx):
        """
        指定されたインデックスのデータを返す

        Args:
            idx: データのインデックス

        Returns:
            (コンテキストのテンソル, ターゲットのテンソル)
        """
        context_idxs, target_idx = self.data[idx]
        return (
            torch.tensor(context_idxs, dtype=torch.long),
            torch.tensor(target_idx, dtype=torch.long)
        )

# データセットとデータローダーを作成
dataset = CBOWDataset(cbow_data)
dataloader = DataLoader(
    dataset,
    batch_size=config.BATCH_SIZE,  # バッチサイズ（一度に処理するデータ数）
    shuffle=True  # データをシャッフル（過学習を防ぐため）
)

# ==========================================
# CBOWモデルの定義
# ==========================================

class CBOW(nn.Module):
    """
    CBOWモデルのニューラルネットワーク

    アーキテクチャ:
        1. 入力: コンテキスト単語のインデックス
        2. 埋め込み層: 各単語をベクトルに変換
        3. 平均化: コンテキストベクトルの平均を計算
        4. 出力層: 語彙全体のスコアを計算
        5. 出力: ターゲット単語の予測
    """

    def __init__(self, vocab_size, embedding_dim):
        """
        Args:
            vocab_size: 語彙サイズ（ユニークな単語の数）
            embedding_dim: 埋め込みベクトルの次元数
        """
        super(CBOW, self).__init__()

        # 埋め込み層の定義
        # 【穴埋め4】: 解答 = Embedding
        # 理由: 単語のインデックスを密なベクトル表現に変換する層
        # 選択肢: [Linear, Embedding, Conv2d, LSTM]
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)

        # 出力層の定義
        # 【穴埋め5】: 解答 = Linear
        # 理由: 埋め込みベクトルから語彙全体のスコアを計算する全結合層
        # 選択肢: [Linear, Embedding, Conv2d, Softmax]
        self.linear = nn.Linear(embedding_dim, vocab_size)

        # 重みの初期化（Xavierの初期化手法）
        # 適切な初期化により学習が安定します
        nn.init.xavier_uniform_(self.embeddings.weight)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, context_idxs):
        """
        順伝播の計算

        Args:
            context_idxs: コンテキスト単語のインデックス (batch_size, context_size)

        Returns:
            logits: 語彙全体のスコア (batch_size, vocab_size)
        """
        # コンテキスト単語を埋め込みベクトルに変換
        # 形状: (batch_size, context_size, embedding_dim)
        embeds = self.embeddings(context_idxs)

        # コンテキストベクトルの平均を計算
        # 【穴埋め6】: 解答 = mean
        # 理由: 複数のコンテキスト単語のベクトルを平均して1つのベクトルにまとめる
        # 選択肢: [sum, mean, max, min]
        # 形状: (batch_size, embedding_dim)
        context_vec = torch.mean(embeds, dim=1)

        # 出力層で語彙全体のスコアを計算
        # 形状: (batch_size, vocab_size)
        logits = self.linear(context_vec)

        return logits

# ==========================================
# モデル、オプティマイザ、損失関数の初期化
# ==========================================

# CBOWモデルのインスタンスを作成
model = CBOW(len(vocab), config.EMBEDDING_DIM)

# オプティマイザの定義（Adamオプティマイザを使用）
# Adamは学習率を自動調整してくれる優れたオプティマイザです
optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

# 損失関数の定義
# 【穴埋め8】: 解答 = CrossEntropyLoss
# 理由: 多クラス分類問題なので、クロスエントロピー損失を使用
# 選択肢: [MSELoss, CrossEntropyLoss, BCELoss, L1Loss]
loss_function = nn.CrossEntropyLoss()

print(f"\n=== モデル情報 ===")
print(f"埋め込み次元: {config.EMBEDDING_DIM}")
print(f"語彙サイズ: {len(vocab)}")
print(f"総パラメータ数: {sum(p.numel() for p in model.parameters()):,}")

# ==========================================
# 学習ループ
# ==========================================

print(f"\n=== 学習開始 ===")
print(f"エポック数: {config.EPOCHS}")
print(f"バッチサイズ: {config.BATCH_SIZE}")
print(f"学習率: {config.LEARNING_RATE}")

# 損失の履歴を記録（後でグラフ化するため）
loss_history = []

for epoch in range(config.EPOCHS):
    total_loss = 0.0
    num_batches = 0

    # モデルを学習モードに設定
    model.train()

    # バッチごとに学習
    for context_batch, target_batch in dataloader:
        # 1. 勾配を初期化（前回の勾配をリセット）
        optimizer.zero_grad()

        # 2. 順伝播（モデルの予測を計算）
        logits = model(context_batch)

        # 3. 損失計算（予測と正解の差を計算）
        loss = loss_function(logits, target_batch)

        # 4. 逆伝播（勾配を計算）
        # 修正: backword() → backward()
        loss.backward()

        # 5. パラメータ更新（勾配を使って重みを更新）
        optimizer.step()

        # 損失を累積
        total_loss += loss.item()
        num_batches += 1

    # エポックごとの平均損失を計算
    avg_loss = total_loss / num_batches
    loss_history.append(avg_loss)

    # 10エポックごとに進捗を表示
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d}/{config.EPOCHS}, Loss: {avg_loss:.4f}")

print("\n学習完了！")

# ==========================================
# 学習曲線の可視化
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
# PCAによる次元削減と可視化
# ==========================================

# モデルを評価モードに設定（Dropout等を無効化）
model.eval()

# 学習済みの埋め込みベクトルを取得
trained_embeddings = model.embeddings.weight.detach().numpy()

# PCAで2次元に圧縮（高次元のベクトルを2次元に圧縮して可視化）
# 【穴埋め9】: 解答 = 2
# 理由: 2次元平面に可視化するため
pca = PCA(n_components=2)

reduced_embeddings = pca.fit_transform(trained_embeddings)

print(f"\nPCA説明分散比: {pca.explained_variance_ratio_}")
print(f"累積説明分散比: {sum(pca.explained_variance_ratio_):.4f}")

# 単語の埋め込みベクトルを2次元平面上に可視化
plt.figure(figsize=(12, 10))

for i, word in enumerate(vocab):
    x, y = reduced_embeddings[i]

    # 単語の種類によって色と形を変える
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

# 凡例を追加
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
# コサイン類似度の計算と評価
# ==========================================

def get_cosine_similarity(word1, word2, model, word_to_idx):
    """
    2単語間のコサイン類似度を計算

    コサイン類似度は、2つのベクトルの方向の類似性を表す指標です。
    -1から1の範囲で、1に近いほど類似しています。

    Args:
        word1: 単語1
        word2: 単語2
        model: 学習済みモデル
        word_to_idx: 単語からインデックスへの辞書

    Returns:
        similarity: コサイン類似度
    """
    # 単語をインデックスに変換
    idx1 = word_to_idx[word1]
    idx2 = word_to_idx[word2]

    # 埋め込みベクトルを取得
    # 【穴埋め10】: 解答 = embeddings
    # 【穴埋め11】: 解答 = embeddings
    # 理由: 埋め込み層の名前は「embeddings」
    vec1 = model.embeddings.weight[idx1]
    vec2 = model.embeddings.weight[idx2]

    # コサイン類似度を計算
    # 修正: cossine_similarity → cosine_similarity
    similarity = torch.nn.functional.cosine_similarity(
        vec1.unsqueeze(0),
        vec2.unsqueeze(0)
    ).item()

    return similarity

def get_most_similar_words(word, model, word_to_idx, idx_to_word, top_k=5):
    """
    指定した単語に最も類似した単語を返す

    Args:
        word: 検索する単語
        model: 学習済みモデル
        word_to_idx: 単語からインデックスへの辞書
        idx_to_word: インデックスから単語への辞書
        top_k: 上位何件を返すか

    Returns:
        similarities: (単語, 類似度) のリスト
    """
    if word not in word_to_idx:
        return []

    word_idx = word_to_idx[word]
    word_vec = model.embeddings.weight[word_idx]

    similarities = []
    for idx, other_word in idx_to_word.items():
        # 自分自身はスキップ
        if other_word == word:
            continue

        other_vec = model.embeddings.weight[idx]
        sim = torch.nn.functional.cosine_similarity(
            word_vec.unsqueeze(0),
            other_vec.unsqueeze(0)
        ).item()

        similarities.append((other_word, sim))

    # 類似度の高い順にソート
    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_k]

# ==========================================
# 評価結果の表示
# ==========================================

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

print("\n" + "="*50)
print("学習と評価が完了しました！")
print("="*50)
