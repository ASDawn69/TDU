# CBOW (Continuous Bag of Words) 改良版

## 📋 改善点の概要

### 1. **センテンス境界の考慮** ⭐重要⭐
**問題点：**
- 元のコードでは全ての文を1つのリストに結合していたため、異なる文の単語が混ざったコンテキストウィンドウが生成される可能性がありました

**改善：**
```python
# 元のコード
corpus = []
for sentence in raw_text:
    corpus.extend(sentence.split())  # 全て1つのリストに

# 改良版
def create_cbow_dataset(sentences, word_to_idx, window_size):
    data = []
    for sentence in sentences:  # 文ごとに処理
        words = sentence.split()
        # 文の中でのみコンテキストを作成
```

**効果：** より意味のあるコンテキストで学習が可能に

---

### 2. **バッチ処理の導入**
**問題点：**
- 1サンプルずつ処理していたため、学習効率が悪い
- GPUを使う場合も並列処理の恩恵を受けられない

**改善：**
```python
# PyTorch DataLoaderを使用
dataset = CBOWDataset(cbow_data)
dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

for context_batch, target_batch in dataloader:
    # バッチ単位で処理
```

**効果：** 学習速度が大幅に向上

---

### 3. **学習率の調整**
**問題点：**
- `lr=0.09` は高すぎる
- 学習が不安定になる可能性

**改善：**
```python
# 元: lr=0.09
# 改良: lr=0.01
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

**効果：** より安定した収束

---

### 4. **学習曲線の可視化**
**追加機能：**
- 損失の履歴を記録
- グラフで学習の進捗を確認可能

```python
loss_history = []
# ... 学習ループ内 ...
loss_history.append(avg_loss)

# グラフ化
plt.plot(loss_history)
```

**効果：** 学習が適切に進んでいるか視覚的に確認可能

---

### 5. **より詳細な評価指標**

**追加した評価機能：**

#### a) カテゴリごとの類似度評価
```python
# カテゴリ内（高いほど良い）
dog <-> cat
apple <-> banana

# カテゴリ間（低いほど良い）
dog <-> apple
```

#### b) トップK類似語の表示
```python
def get_most_similar_words(word, model, word_to_idx, idx_to_word, top_k=5):
    # 指定した単語に最も類似した単語を返す
```

**効果：** モデルの性能をより詳細に評価可能

---

### 6. **重みの初期化**
**追加：**
```python
# Xavier初期化を明示的に実行
nn.init.xavier_uniform_(self.embeddings.weight)
nn.init.xavier_uniform_(self.linear.weight)
```

**効果：** より安定した学習の開始

---

### 7. **設定の一元管理**
**改善：**
```python
class Config:
    EMBEDDING_DIM = 16
    WINDOW_SIZE = 2
    EPOCHS = 100
    BATCH_SIZE = 32
    LEARNING_RATE = 0.01
    SEED = 1
```

**効果：** ハイパーパラメータの管理が容易に

---

### 8. **統計情報の表示**
**追加：**
- 語彙サイズ
- 総単語数
- 学習データ数
- 最頻出単語
- モデルのパラメータ数
- PCAの説明分散比

**効果：** データセットとモデルの理解が深まる

---

### 9. **可視化の改善**
**改善点：**
- マーカーの種類でカテゴリを区別
- 凡例の追加
- PCAの説明分散比を軸ラベルに表示
- 高解像度でグラフを保存

**効果：** より分かりやすい可視化

---

### 10. **モデルの保存機能**
**追加：**
```python
torch.save({
    'embeddings': model.embeddings.weight.detach(),
    'word_to_idx': word_to_idx,
    'idx_to_word': idx_to_word,
    'config': {...}
}, 'cbow_embeddings.pt')
```

**効果：** 学習済みモデルを再利用可能

---

## 🚀 使用方法

```bash
python cbow_improved.py
```

### 出力ファイル：
- `loss_curve.png` - 学習曲線
- `word_embeddings_pca.png` - 埋め込みベクトルの可視化
- `cbow_embeddings.pt` - 学習済みモデル

---

## 🎯 さらなる改善案

### 1. **負例サンプリング (Negative Sampling)**
現在のCrossEntropyLossは全語彙に対してSoftmaxを計算するため、語彙が大きくなると遅い
```python
# 実装例
loss_function = nn.NLLLoss()
# ネガティブサンプリングを実装
```

### 2. **サブワード化**
未知語に対応するため、BPEなどのサブワード化を導入

### 3. **検証データセットの分割**
```python
from sklearn.model_selection import train_test_split
train_data, val_data = train_test_split(cbow_data, test_size=0.2)
```

### 4. **早期停止 (Early Stopping)**
過学習を防ぐため

### 5. **学習率スケジューラ**
```python
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer)
```

### 6. **より大規模なデータセット**
実際のテキストコーパス（Wikipedia、ニュース記事など）を使用

---

## 📊 期待される結果

### 学習が成功している場合：
- ✅ 損失が順調に減少
- ✅ 動物同士（dog, cat, horse）の類似度が高い
- ✅ 果物同士（apple, banana, orange）の類似度が高い
- ✅ 動物と果物の類似度は低い
- ✅ PCA可視化で動物と果物が別のクラスタを形成

---

## 📖 コード構造

```
cbow_improved.py
├── 1. 設定 (Config クラス)
├── 2. データセット定義
├── 3. 語彙構築
├── 4. データセット作成（センテンス境界考慮）
├── 5. PyTorch Dataset & DataLoader
├── 6. モデル定義 (CBOW クラス)
├── 7. 学習ループ
├── 8. 学習曲線可視化
├── 9. 埋め込みベクトル可視化 (PCA)
├── 10. 評価（コサイン類似度）
└── 11. モデル保存
```

---

## 💡 学習のポイント

### ハイパーパラメータの調整：
- `EMBEDDING_DIM`: 大きいほど表現力が高いが、過学習のリスクも
- `WINDOW_SIZE`: 大きいほど広い文脈を考慮
- `LEARNING_RATE`: 小さいと収束が遅い、大きいと不安定
- `BATCH_SIZE`: 大きいと安定するが、メモリ使用量が増加

### よくある問題と対処法：
1. **損失が下がらない**
   - 学習率を下げる
   - エポック数を増やす
   - データを増やす

2. **過学習している**
   - データを増やす
   - 埋め込み次元を減らす
   - Dropoutを追加

3. **類似度が期待通りでない**
   - データが少なすぎる可能性
   - ウィンドウサイズを調整
   - エポック数を増やす
