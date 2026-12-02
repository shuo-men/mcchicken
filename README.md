# McChicken (refactored fork)

鶏舎カメラの映像から YOLOv5 でブロイラーを検出し、給餌器（F1〜F6）ごとの羽数や、休息中の鶏の近接ネットワーク統計を求めるプロジェクトです。

[metalpole/mcchicken](https://github.com/metalpole/mcchicken) の fork で、「人工知能応用特論Ⅰ」期末レポートの課題として書き直しました。
元の作者によるレポートは [`AudioT_V2_FinalReport.pdf`](AudioT_V2_FinalReport.pdf) にあります。

## 元のコードからの変更

- Jupyter notebook を `src/mcchicken/` の Python パッケージに移植した
- uv で依存関係を管理するようにした（`pyproject.toml` + `uv.lock`）
- 全関数に型ヒントを付けた（`mypy --strict` で検査）
- pytest によるテストを 106 件追加した
- テストで見つかった不具合を修正した
  - 給餌器の境界上にいる鶏が数えられない
  - 検出のないフレームで時間軸がずれる
  - `str.strip("mp4")` で拡張子を外そうとしていた
  - その他（詳細は各 `fix` コミットを参照）
- YOLOv5 の学習と検出を現在の PyTorch で動かせるようにした

## セットアップ

[uv](https://docs.astral.sh/uv/) が必要です（Python 3.13 は uv が自動で用意します）。

```bash
git clone https://github.com/shuo-men/mcchicken.git
cd mcchicken
uv sync
```

### Dev Container を使う場合

VS Code の Dev Containers 拡張機能で **Reopen in Container** を選ぶと、Linux の解析用環境が作られ、`uv sync` まで自動で実行されます（設定は `.devcontainer/`）。

- 対象は解析用のパッケージだけです。YOLOv5 は GPU と古い依存関係が必要なため含めていません。
- コンテナ内の `.venv` は Docker のボリュームに置いています。そのため、ホスト側の `.venv` は上書きされません。

## 使い方

| モジュール | 内容 | 移植元 |
| --- | --- | --- |
| `counting` | 給餌器ごとの羽数 | `counting.ipynb` |
| `network` | 近接ネットワーク統計 | `network.ipynb` |
| `create_annot` | アノテーション CSV → YOLO ラベル | `create_annot.py` |
| `training` | YOLOv5 の学習曲線（mAP） | `plotting.ipynb` |
| `figure` | 採食エリアの説明図 | `plotting.ipynb` |
| `frame` | 動画から N 秒ごとにフレームを抽出 | `frame_capture_write.ipynb` |

`uv run python -m mcchicken.<モジュール> --help` でオプションの一覧が表示されます。
結果は既定で `outputs/` に保存されます。
以下はリポジトリ内のサンプルデータだけで実行できます。

```bash
uv run python -m mcchicken.counting Data/aws_labelled_data/labels --first-frame 0 --start 07:00:00 --window 3
uv run python -m mcchicken.network  Data/aws_labelled_data/labels --first-frame 0 --start 07:00:00 --window 3
uv run python -m mcchicken.create_annot Data/aws_labelled_data/annot.csv outputs/labels
uv run python -m mcchicken.training Code/yolov5/runs/train/yolov5s_results/results.txt
uv run python -m mcchicken.figure Code/yolov5/yolov5-3/valid/images/valid_1.jpg
```

`counting` と `network` には、YOLOv5 の `detect.py --save-txt` が出力するラベルディレクトリ（`<動画名>_<フレーム番号>.txt`）を渡します。

- YOLOv5 はフレーム番号を 1 から振ります。サンプルデータは 0 から始まるので `--first-frame 0` を指定しています。
- 検出がないフレームについては、YOLOv5 はファイルを出力しません。途中の欠けたフレームは 0 羽として扱います。
- 末尾のフレームが欠けている可能性があるときは、`--n-frames` で動画の総フレーム数を指定してください。

## YOLOv5 の学習・検出

`Code/yolov5/` には、YOLOv5（コミット `886f1c03`）、学習データセット（`yolov5-3/`）、元の作者の学習結果（`runs/train/`）が含まれています。
古い numpy が必要なので、解析用とは別の環境を作ります。

```bash
cd Code/yolov5
uv venv --python 3.10 .venv-yolov5
uv pip install --python .venv-yolov5 torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-yolov5 -r requirements.txt
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1    # PowerShell: $env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"

# 学習（元の作者と同じ設定。Windows では --workers 0 が必要）
.venv-yolov5/Scripts/python train.py --img 1952 --batch 8 --epochs 200 --data yolov5-3/data.yaml \
    --cfg ./models/custom_yolov5s.yaml --weights '' --name yolov5s_results --cache --workers 0

# 検出（runs/detect/exp*/labels/ がそのまま counting / network の入力になる）
.venv-yolov5/Scripts/python detect.py --weights runs/train/yolov5s_results/weights/best.pt \
    --img 1952 --conf 0.5 --source <video>.avi --save-txt
```

- PyTorch はハードウェアに合わせて選びます（RTX 50 シリーズは CUDA 12.8 版が必要）。そのため `requirements.txt` には含めていません。
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` は、PyTorch 2.6 以降で重みやラベルキャッシュを読み込むために必要です。任意のコードが実行されうるため、信頼できるファイルにだけ使ってください。
- 現在の PyTorch で学習するため、`utils/loss.py` を 1 行修正しました（YOLOv5 本体への変更はこれのみ）。また `requirements.txt` に `requests` を追加し、numpy を 1.24 未満に制限しました。
- macOS / Linux では `.venv-yolov5/Scripts/python` を `.venv-yolov5/bin/python` に読み替えてください。

Windows 11 / RTX 5070 Ti / torch 2.11.0+cu128 で、次のことを確認しました。

- 20 エポックの学習（検証 mAP@.5 = 0.865）
- 元の作者の `best.pt` を使った検出
- 検出結果を `counting` で集計できること

## 開発

```bash
uv run pytest
uv run mypy
uv run ruff check src tests
```

`Code/yolov5/` は外部のコードなので、検査の対象外です。
テスト・mypy・ruff は、Windows 上と Dev Container（Linux）上の両方で通ることを確認しています。
元の解析で使われた動画と検出結果はリポジトリに含まれていないため、テストではサンプルデータと、テスト内で生成したデータを使っています。
