# CBOW 演習課題（初学者向け）

## 📚 この演習について

この演習は**PyTorch初学者**向けに設計されています。
1ワード単位の穴埋め問題（全23箇所）を解くことで、CBOWモデルとPyTorchの基礎を学びます。

---

## 🎯 学習目標

この演習を通じて、以下のスキルを習得します：

1. **CBOWモデルの理解**
   - 単語埋め込みの仕組み
   - コンテキストウィンドウの概念

2. **PyTorchの基礎**
   - `nn.Embedding` (埋め込み層)
   - `nn.Linear` (全結合層)
   - 学習ループの書き方

3. **ハイパーパラメータ**
   - 各パラメータの役割
   - 実験的なアプローチ

---

## 📝 演習の流れ

### ステップ1: ファイルを開く
```bash
# エディタで開く
code cbow_exercise_easy.py
```

### ステップ2: 穴埋めを探す
ファイル内の `_____`（アンダースコア5つ）を探してください。
全部で**23箇所**あります。

### ステップ3: ヒントを読む
各穴埋めには、以下のヒントがあります：
- 📝 何を入れるべきかの説明
- 💡 選択肢（複数の中から選ぶ）
- 📖 関連する概念の説明

### ステップ4: 穴埋めを実行
アンダースコアを正しい単語に置き換えてください。

### ステップ5: 実行してテスト
```bash
python cbow_exercise_easy.py
```

### ステップ6: 結果を確認
- エラーが出なければ成功！
- グラフが2つ生成されます
- 類似度が表示されます

---

## 📋 穴埋め箇所の概要

| No. | カテゴリ | 穴埋め内容 | 難易度 |
|-----|---------|-----------|--------|
| 1-5 | データセット作成 | `window_size`, `word_to_idx` など | ⭐ |
| 6-7 | モデル定義（層） | `Embedding`, `Linear` | ⭐⭐ |
| 8-10 | モデル定義（順伝播） | `embeddings`, `mean`, `linear` | ⭐⭐ |
| 11-12 | オプティマイザ | `Adam`, `CrossEntropyLoss` | ⭐ |
| 13-17 | 学習ループ | `zero_grad`, `backward`, `step` など | ⭐⭐⭐ |
| 18-19 | PCA | `2`, `fit_transform` | ⭐ |
| 20-23 | コサイン類似度 | `embeddings`, `cosine_similarity` など | ⭐⭐ |

**合計: 23箇所**

---

## 💡 穴埋めの例

### 例1: 簡単な穴埋め
```python
# 問題
pca = PCA(n_components=_____)

# ヒント: 2次元に圧縮したいので「2」を入れます

# 答え
pca = PCA(n_components=2)
```

### 例2: 関数名の穴埋め
```python
# 問題
optimizer._____()

# ヒント: 勾配をゼロにする関数は「zero_grad」です

# 答え
optimizer.zero_grad()
```

### 例3: 層の定義
```python
# 問題
self.embeddings = nn._____(vocab_size, embedding_dim)

# ヒント: 埋め込み層は「Embedding」です
# 選択肢: [Linear, Embedding, Conv2d, LSTM]

# 答え
self.embeddings = nn.Embedding(vocab_size, embedding_dim)
```

---

## 📁 必要なファイル

```
TDU/
├── cbow_exercise_easy.py       # 【これを編集】穴埋め問題
├── ANSWER_SHEET.md             # 【答え合わせ用】全ての解答
├── EXERCISE_README_EASY.md     # このファイル
└── experiment_template.md      # 実験記録用
```

---

## ✅ 正解の確認方法

### 方法1: プログラムを実行
```bash
python cbow_exercise_easy.py
```
- エラーが出なければ、穴埋めは正しい可能性が高い
- 学習曲線が表示されるか確認

### 方法2: 解答シートで確認
```bash
# ANSWER_SHEET.md を開く
code ANSWER_SHEET.md
```
- 全23箇所の答えが載っています
- 自分の答えと比較してください

### 方法3: 完成版と比較
```bash
# 解答例のコードを実行
python cbow_exercise_solution.py
```
- 同じ結果になるか確認

---

## 🎓 課題

### 課題A: 穴埋めを完成させる（必須）
**目標:** 全23箇所の穴埋めを正しく埋める

**手順:**
1. `cbow_exercise_easy.py` を開く
2. `_____` を探して、1つずつ埋める
3. ヒントと選択肢を参考にする
4. わからなければ `ANSWER_SHEET.md` を見る
5. 全て埋めたら実行してテスト

**成功の基準:**
- [ ] エラーなく実行できる
- [ ] 2つのグラフが生成される
- [ ] 類似度が表示される
- [ ] 損失が減少している

---

### 課題B: パラメータ調整実験（推奨）
**目標:** 異なるパラメータで実験し、影響を理解する

**実験項目:**
```python
class Config:
    EMBEDDING_DIM = 16    # 試す値: 8, 16, 32
    WINDOW_SIZE = 2       # 試す値: 1, 2, 3
    LEARNING_RATE = 0.01  # 試す値: 0.001, 0.01, 0.1
```

**記録すること:**
1. 使用したパラメータ
2. 最終的な損失値
3. 類似度の変化
4. 観察したこと

**記録先:** `experiment_template.md`

---

### 課題C: 実験レポート作成（推奨）
**目標:** 実験結果を整理し、考察する

**レポートに含めること:**
1. 実験設定
2. 結果（数値、グラフ）
3. 観察事項
4. 考察（なぜそうなったか）

---

## 📊 期待される結果

### 学習曲線
```
Epoch   1: Loss ≈ 3.0
Epoch  10: Loss ≈ 2.0
Epoch  50: Loss ≈ 1.3
Epoch 100: Loss ≈ 1.0
```
→ だんだん減少すれば成功！

### 類似度
```
カテゴリ内（高いほど良い）:
  dog <-> cat:      0.80 ~ 0.95 ✓
  apple <-> banana: 0.80 ~ 0.95 ✓

カテゴリ間（低いほど良い）:
  dog <-> apple:    0.30 ~ 0.60 ✓
```

### PCA可視化
- 🔴 動物（dog, cat, horse）が近くに集まる
- 🟢 果物（apple, banana, orange）が近くに集まる
- ⚪ 両グループが分離される

---

## 🆘 よくある質問

### Q1: `_____` には何を入れればいいですか？
**A:** ヒントと選択肢を見てください。例：
```python
# 問題
self.embeddings = nn._____(vocab_size, embedding_dim)

# ヒント: 埋め込み層は「Embedding」です
# 選択肢: [Linear, Embedding, Conv2d, LSTM]

# → 答えは「Embedding」
```

### Q2: どこから始めればいいですか？
**A:** 順番に埋めていくのがおすすめです：
1. まず【課題2】のデータセット作成（穴埋め1-5）
2. 次に【課題3】のモデル定義（穴埋め6-12）
3. そして【課題4】の学習ループ（穴埋め13-17）
4. 最後に【課題5-6】（穴埋め18-23）

### Q3: エラーが出ます
**A:** よくあるエラー：
```python
# エラー: NameError: name 'window_size' is not defined
# → 穴埋め1-3を確認

# エラー: AttributeError: 'NoneType' object has no attribute
# → 穴埋め6-7を確認（Noneのままになっている）

# エラー: RuntimeError: Expected object of type torch.LongTensor
# → データ型を確認
```

### Q4: 答えがわかりません
**A:** 以下の順で確認してください：
1. その場所のヒントを読む
2. 選択肢から選ぶ
3. `ANSWER_SHEET.md` の解説を読む
4. `cbow_exercise_solution.py` を見る

### Q5: パラメータ実験はどうすればいいですか？
**A:**
```python
# 1. Configクラスの値を変更
class Config:
    EMBEDDING_DIM = 32  # 16から32に変更

# 2. 実行
python cbow_exercise_easy.py

# 3. 結果を記録
# experiment_template.md に記入

# 4. 元に戻して別のパラメータを試す
```

---

## 🎯 重要な概念（覚えておこう）

### 1. 埋め込み層 (Embedding)
```python
nn.Embedding(vocab_size, embedding_dim)
```
- 単語を数値ベクトルに変換する
- 語彙サイズ × 埋め込み次元 の行列

### 2. 全結合層 (Linear)
```python
nn.Linear(in_features, out_features)
```
- 線形変換を行う
- y = Wx + b

### 3. 学習ループの5ステップ
```python
optimizer.zero_grad()    # 1. 勾配リセット
output = model(input)    # 2. 順伝播
loss = criterion(...)    # 3. 損失計算
loss.backward()          # 4. 逆伝播
optimizer.step()         # 5. 更新
```
**この順番を覚えましょう！**

### 4. コサイン類似度
```python
cosine_similarity(vec1, vec2)
```
- 2つのベクトルがどれだけ似ているか
- 範囲: -1（逆）~ 0（無関係）~ 1（同じ）

---

## 📚 参考資料

### ファイル
- `ANSWER_SHEET.md` - 全ての解答と解説
- `cbow_exercise_solution.py` - 完成版のコード
- `EXERCISE_README.md` - より詳しい説明（上級者向け）

### PyTorchの公式ドキュメント
- nn.Embedding: https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
- nn.Linear: https://pytorch.org/docs/stable/generated/torch.nn.Linear.html
- optim.Adam: https://pytorch.org/docs/stable/generated/torch.optim.Adam.html

---

## ✨ 完成したら

### 1. 動作確認
```bash
python cbow_exercise_easy.py
```
以下が生成されることを確認：
- ✅ `exercise_loss_curve.png`
- ✅ `exercise_word_embeddings_pca.png`

### 2. 結果の確認
- 損失が減少している
- 類似度が妥当な値
- PCAでグループが分離

### 3. パラメータ実験（任意）
- 異なる値で3回以上実行
- `experiment_template.md` に記録

### 4. 考察（任意）
- なぜそうなったか考える
- レポートにまとめる

---

## 🎉 頑張ってください！

この演習を通じて、以下が身につきます：
- ✅ PyTorchの基本的な使い方
- ✅ CBOWモデルの仕組み
- ✅ 単語埋め込みの概念
- ✅ 機械学習の実験方法

**困ったら:**
1. ヒントを読む
2. 選択肢から選ぶ
3. `ANSWER_SHEET.md` を見る
4. 完成版と比較する

**質問があれば、いつでも聞いてください！**

---

**推奨学習時間:** 2-3時間（穴埋め1時間 + 実験1-2時間）

**対象レベル:** PyTorch初学者、機械学習の基礎知識あり
