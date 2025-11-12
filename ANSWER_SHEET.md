# CBOW演習 解答シート

このシートには `cbow_exercise_easy.py` の穴埋め問題の解答がまとめられています。

---

## 📝 穴埋め問題一覧（全23箇所）

### 【課題2】データセット作成（5箇所）

#### 穴埋め1
```python
for i in range(window_size, len(words) - _____):
```
**答え:** `window_size`
**解説:** 右側のウィンドウサイズ分、端を避ける必要があります。

---

#### 穴埋め2
```python
for j in range(1, _____ + 1):
```
**答え:** `window_size`
**解説:** 左側のコンテキストをwindow_size個取得します。

---

#### 穴埋め3
```python
for j in range(1, _____ + 1):
```
**答え:** `window_size`
**解説:** 右側のコンテキストをwindow_size個取得します。

---

#### 穴埋め4
```python
context_idxs = [_____[w] for w in context]
```
**答え:** `word_to_idx`
**解説:** 単語を数値インデックスに変換する辞書です。

---

#### 穴埋め5
```python
target_idx = _____[target]
```
**答え:** `word_to_idx`
**解説:** ターゲット単語も数値インデックスに変換します。

---

### 【課題3】モデルの定義（5箇所）

#### 穴埋め6
```python
self.embeddings = nn._____(vocab_size, embedding_dim)
```
**答え:** `Embedding`
**解説:** 単語を埋め込みベクトルに変換する層です。
**選択肢:** [Linear, Embedding, Conv2d, LSTM]

---

#### 穴埋め7
```python
self.linear = nn._____(embedding_dim, vocab_size)
```
**答え:** `Linear`
**解説:** 全結合層（線形層）です。
**選択肢:** [Linear, Embedding, Conv2d, Softmax]

---

#### 穴埋め8
```python
embeds = self._____(context_idxs)
```
**答え:** `embeddings`
**解説:** `__init__`で定義した埋め込み層を使います。

---

#### 穴埋め9
```python
context_vec = torch._____(embeds, dim=1)
```
**答え:** `mean`
**解説:** コンテキストベクトルの平均を取ります。
**選択肢:** [sum, mean, max, min]

---

#### 穴埋め10
```python
logits = self._____(context_vec)
```
**答え:** `linear`
**解説:** `__init__`で定義した出力層を使います。

---

### 【課題3.5】オプティマイザと損失関数（2箇所）

#### 穴埋め11
```python
optimizer = optim._____(model.parameters(), lr=config.LEARNING_RATE)
```
**答え:** `Adam`
**解説:** Adamオプティマイザを使用します。
**選択肢:** [SGD, Adam, RMSprop, Adagrad]

---

#### 穴埋め12
```python
loss_function = nn._____()
```
**答え:** `CrossEntropyLoss`
**解説:** 多クラス分類に使用する損失関数です。
**選択肢:** [MSELoss, CrossEntropyLoss, BCELoss, L1Loss]

---

### 【課題4】学習ループ（5箇所）

#### 穴埋め13
```python
optimizer._____()
```
**答え:** `zero_grad`
**解説:** 勾配を初期化（ゼロにする）します。

---

#### 穴埋め14
```python
logits = _____(context_batch)
```
**答え:** `model`
**解説:** モデルに入力を渡して順伝播します。

---

#### 穴埋め15
```python
loss = _____(logits, target_batch)
```
**答え:** `loss_function`
**解説:** 予測と正解から損失を計算します。

---

#### 穴埋め16
```python
loss._____()
```
**答え:** `backward`
**解説:** 誤差逆伝播を実行して勾配を計算します。

---

#### 穴埋め17
```python
optimizer._____()
```
**答え:** `step`
**解説:** 計算した勾配を使ってパラメータを更新します。

---

### 【課題5】PCA（2箇所）

#### 穴埋め18
```python
pca = PCA(n_components=_____)
```
**答え:** `2`
**解説:** 2次元に圧縮して可視化します。

---

#### 穴埋め19
```python
reduced_embeddings = pca._____(trained_embeddings)
```
**答え:** `fit_transform`
**解説:** PCAをフィッティングして変換を実行します。
**選択肢:** [fit, transform, fit_transform, predict]

---

### 【課題6】コサイン類似度（4箇所）

#### 穴埋め20
```python
vec1 = model._____.weight[idx1]
```
**答え:** `embeddings`
**解説:** 埋め込み層の重み（=学習済み埋め込みベクトル）を取得します。

---

#### 穴埋め21
```python
vec2 = model._____.weight[idx2]
```
**答え:** `embeddings`
**解説:** 2つ目の単語の埋め込みベクトルも同様に取得します。

---

#### 穴埋め22
```python
similarity = torch.nn.functional._____(
```
**答え:** `cosine_similarity`
**解説:** 2つのベクトル間のコサイン類似度を計算します。

---

#### 穴埋め23
```python
similarities.sort(key=lambda x: x[1], reverse=_____)
```
**答え:** `True`
**解説:** 類似度が高い順（降順）にソートします。

---

## 📊 穴埋め箇所の分類

| カテゴリ | 穴埋め数 | 難易度 |
|---------|---------|--------|
| データセット作成 | 5箇所 | ★☆☆ |
| モデル定義 | 5箇所 | ★★☆ |
| オプティマイザ/損失 | 2箇所 | ★☆☆ |
| 学習ループ | 5箇所 | ★★★ |
| PCA | 2箇所 | ★☆☆ |
| コサイン類似度 | 4箇所 | ★★☆ |

---

## 🎯 重要な概念

### 1. 埋め込み層 (nn.Embedding)
```python
nn.Embedding(vocab_size, embedding_dim)
```
- **入力:** 単語のインデックス（整数）
- **出力:** embedding_dim次元のベクトル
- **役割:** 単語を連続的なベクトル空間に変換

### 2. 線形層 (nn.Linear)
```python
nn.Linear(in_features, out_features)
```
- **入力:** in_features次元のベクトル
- **出力:** out_features次元のベクトル
- **役割:** 重み行列との積を計算

### 3. 平均 (torch.mean)
```python
torch.mean(tensor, dim=1)
```
- **dim=0:** 行方向の平均
- **dim=1:** 列方向の平均
- **役割:** コンテキストベクトルを1つにまとめる

### 4. 学習ループの5ステップ
```python
optimizer.zero_grad()        # 1. 勾配リセット
logits = model(input)        # 2. 順伝播
loss = loss_function(...)    # 3. 損失計算
loss.backward()              # 4. 逆伝播
optimizer.step()             # 5. パラメータ更新
```

### 5. PCA (主成分分析)
```python
pca = PCA(n_components=2)
reduced = pca.fit_transform(data)
```
- **役割:** 高次元データを低次元に圧縮
- **n_components:** 圧縮後の次元数
- **説明分散比:** どれだけ情報を保持できたか

### 6. コサイン類似度
```python
torch.nn.functional.cosine_similarity(vec1, vec2)
```
- **範囲:** -1 ~ 1
- **1に近い:** 似ている
- **0に近い:** 無関係
- **-1に近い:** 逆方向

---

## 💡 よくある間違いと対処法

### 間違い1: `nn.Linear` を `nn.Embedding` に使う
```python
# ❌ 間違い
self.embeddings = nn.Linear(vocab_size, embedding_dim)

# ✅ 正しい
self.embeddings = nn.Embedding(vocab_size, embedding_dim)
```

### 間違い2: `zero_grad()` を忘れる
```python
# ❌ 間違い（勾配が蓄積される）
logits = model(input)
loss = loss_function(logits, target)
loss.backward()
optimizer.step()

# ✅ 正しい
optimizer.zero_grad()  # 勾配をリセット
logits = model(input)
loss = loss_function(logits, target)
loss.backward()
optimizer.step()
```

### 間違い3: `torch.sum` を使う
```python
# ❌ 間違い（合計になる）
context_vec = torch.sum(embeds, dim=1)

# ✅ 正しい（平均）
context_vec = torch.mean(embeds, dim=1)
```

### 間違い4: PCAの次元数を間違える
```python
# ❌ 間違い（3次元プロットは難しい）
pca = PCA(n_components=3)

# ✅ 正しい（2次元で可視化）
pca = PCA(n_components=2)
```

---

## 🔍 デバッグのコツ

### 1. shape を確認する
```python
print(f"embeds.shape: {embeds.shape}")
# 期待: (batch_size, context_size, embedding_dim)

print(f"context_vec.shape: {context_vec.shape}")
# 期待: (batch_size, embedding_dim)

print(f"logits.shape: {logits.shape}")
# 期待: (batch_size, vocab_size)
```

### 2. 型を確認する
```python
print(f"context_idxs dtype: {context_idxs.dtype}")
# 期待: torch.int64 または torch.long

print(f"target_idx dtype: {target_idx.dtype}")
# 期待: torch.int64 または torch.long
```

### 3. 損失が減少しているか確認
```python
# 学習が進んでいるか確認
print(f"Epoch 1 loss: {loss_history[0]:.4f}")
print(f"Epoch 10 loss: {loss_history[9]:.4f}")
print(f"Epoch 100 loss: {loss_history[-1]:.4f}")
# 期待: だんだん小さくなる
```

---

## ✅ 自己採点チェックリスト

### 基本（必須）
- [ ] 全23箇所の穴埋めを完了した
- [ ] プログラムがエラーなく実行できる
- [ ] 学習曲線のグラフが生成される
- [ ] PCA可視化のグラフが生成される
- [ ] 損失が順調に減少している

### 結果の妥当性
- [ ] 最終損失が1.0～1.5程度になっている
- [ ] 動物同士の類似度が0.7以上
- [ ] 果物同士の類似度が0.7以上
- [ ] 動物と果物の類似度が0.6以下
- [ ] PCAで動物と果物が分離されている

### 発展（推奨）
- [ ] パラメータを変更して3つ以上実験した
- [ ] experiment_template.md に結果を記録した
- [ ] なぜそうなったかを考察できる

---

## 📚 参考: PyTorchの主要な関数

### テンソル操作
```python
torch.tensor([1, 2, 3])          # テンソルの作成
torch.mean(tensor, dim=1)        # 平均
torch.sum(tensor, dim=1)         # 合計
tensor.unsqueeze(0)              # 次元を追加
tensor.item()                    # スカラー値を取得
```

### ニューラルネットワーク
```python
nn.Embedding(num, dim)           # 埋め込み層
nn.Linear(in_dim, out_dim)       # 全結合層
nn.CrossEntropyLoss()            # 損失関数
```

### オプティマイザ
```python
optim.Adam(params, lr=0.01)      # Adamオプティマイザ
optimizer.zero_grad()            # 勾配をゼロに
optimizer.step()                 # パラメータ更新
```

### その他
```python
model.train()                    # 学習モード
model.eval()                     # 評価モード
tensor.detach()                  # 計算グラフから切り離す
tensor.numpy()                   # NumPy配列に変換
```

---

頑張ってください！全ての穴埋めが完了すると、CBOWモデルが動作します。
