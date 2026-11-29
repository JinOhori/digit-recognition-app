# 手書き数字認識アプリ

キャンバスに書いた 0〜9 の数字を、scikit-learn で学習したモデルが予測する Streamlit アプリです。

## ローカルで起動する

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Streamlit Community Cloud に公開する

1. このフォルダを GitHub リポジトリへアップロードします。
2. `app.py`、`requirements.txt`、`digit_model.pkl` を必ず含めます。
3. [Streamlit Community Cloud](https://share.streamlit.io/) で GitHub を接続し、リポジトリ・ブランチ・`app.py` を選んで公開します。

`digit_model.pkl` はアプリが起動時に読み込むため、公開先にも必要です。公開リポジトリでは誰でもダウンロードできるので、モデルに個人情報や秘密情報を含めないでください。

このアプリは秘密情報を使用しません。将来 API キーなどを追加する場合は、GitHub に書かず、Community Cloud の **Advanced settings > Secrets** に登録してください。
