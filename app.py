
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


st.set_page_config(page_title="手書き数字認識アプリ", page_icon="🔢")
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "digit_model.pkl"


@st.cache_resource
def load_model(model_path: str):
    """Load the bundled model once per Streamlit process."""
    return joblib.load(model_path)


def preprocess_digit(image_data: np.ndarray) -> tuple[Image.Image, np.ndarray] | None:
    """Convert a canvas image to the 8x8, 0-16 format used by sklearn digits."""
    grayscale = Image.fromarray(image_data.astype("uint8")).convert("L")
    inverted = 255 - np.asarray(grayscale)
    mask = inverted > 30
    if not mask.any():
        return None

    ys, xs = np.where(mask)
    cropped = inverted[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = cropped.shape
    side = max(height, width)
    margin = max(1, int(side * 0.15))
    canvas_side = side + margin * 2

    square = Image.new("L", (canvas_side, canvas_side), color=0)
    square.paste(
        Image.fromarray(cropped),
        ((canvas_side - width) // 2, (canvas_side - height) // 2),
    )
    resized = square.resize((8, 8), Image.Resampling.LANCZOS)
    features = np.asarray(resized, dtype=np.float64) / 255 * 16
    return resized, features


st.title("手書き数字認識アプリ")
st.write("キャンバスに 0〜9 の数字を1つ書いて、「数字を認識」を押してください。")

if not MODEL_PATH.is_file():
    st.error("学習済みモデル（digit_model.pkl）が見つかりません。アプリと同じフォルダに置いてください。")
    st.stop()

try:
    model = load_model(str(MODEL_PATH))
except Exception as error:
    st.error("学習済みモデルを読み込めませんでした。依存関係のバージョンを確認してください。")
    st.exception(error)
    st.stop()

canvas_result = st_canvas(
    stroke_width=15,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=280,
    width=280,
    drawing_mode="freedraw",
    return_image_data=True,
    key="canvas",
)

processed = None
if canvas_result.image_data is not None:
    processed = preprocess_digit(canvas_result.image_data)

if processed is None:
    st.info("数字を書いてから認識してください。")
else:
    preview, features = processed
    st.caption("モデルに渡す前処理後の 8×8 画像")
    st.image(preview.resize((160, 160)), width=160)

if st.button("数字を認識", type="primary", disabled=processed is None):
    _, features = processed
    prediction = model.predict(features.reshape(1, 64))
    st.success(f"AIの予測結果：{prediction[0]}")

