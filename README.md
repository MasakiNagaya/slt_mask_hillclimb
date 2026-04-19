## Repository Structure

- `common.py`: MNIST 用の全結合モデル定義、データローダ、評価関数、CSV 保存関数。
- `init_weight.py`: 重み初期値を生成するスクリプト。`KN` と `SKC` の初期化に対応。
- `imp.py`: 初期重みから学習を行い、Random / Large Final / Large Final Same Sign の pruning score を作るスクリプト。
- `stable_hc.py`: 固定 `flip_bits` の stable hill-climbing により疎マスクを探索するメイン実験スクリプト。
- `judge_std.py`: `judge_batches` による損失推定のばらつきを評価する補助スクリプト。
- `plot_variance_eval.py`: 分散評価実験の `summary.csv` / `raw_losses.csv` から図を作るスクリプト。
- `exp4-1.sh`: 第4章実験その1。`flip_bits` を変えた hill-climbing 実行用スクリプト。
- `exp4-2.sh`: 第4章実験その2。疎度を変えた hill-climbing 実行用スクリプト。
- `exp4-3.sh`: 第4章実験その3。freeze 関連パラメータを変えた hill-climbing 実行用スクリプト。
- `exp5.sh`: 第5章実験。4種類の score checkpoint と freeze rate を横断する一括実行スクリプト。
- `exp5-2.sh`: 第5章実験の別設定版一括実行スクリプト。

- `results/`: 実験結果一式。
- `results/exp4-1_flipbits-2000step/`: `flip_bits` 依存性の実験結果と作図 notebook。
- `results/exp4-2_sparsity-f=0/`: freeze なしで疎度を変えた実験結果。`seed_*` ごとに CSV を保存。
- `results/exp4-3_frozen/`: freeze 設定を変えた実験結果と作図 notebook。
- `results/exp4-4_data-tradeoff/`: `judge_batches` と推定誤差のトレードオフに関する結果。
- `results/exp4-4_data-tradeoff/judge_batches/`: `judge_batches` 別の生データと notebook。
- `results/exp4-4_data-tradeoff/delta/`: `judge_batches` ごとの差分集計結果と notebook。
- `results/ch5/`: 第5章で使う集計結果。
- `results/ch5/summary_ch5.csv`: 第5章実験の横断サマリ。
- `results/ch5/exp5/`: 第5章の各ランの詳細結果。
- `results/ch5/exp5/<tag>/fr<rate>/seed<seed>/`: 各条件・各 seed の HC ログ CSV と実行ログ。
- `results/ch5/exp5/plot.ipynb`: 第5章結果確認用 notebook。

## Note

- 基本的な利用順序は、`init_weight.py` で初期重みを生成し、`imp.py` で pruning score を作成し、`stable_hc.py` で疎マスク探索を行う流れです。
- 一部のスクリプトや notebook には、元のローカル環境で使っていた絶対パスが残っています。
