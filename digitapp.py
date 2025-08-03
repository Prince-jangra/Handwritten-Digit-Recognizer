import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

model = tf.keras.models.load_model("digit_recognizer_model.keras")
st.set_page_config(page_title="Handwritten Digit Recognizer", page_icon="🖊️", layout="wide")

# --------- CSS Styling ----------
st.markdown("""
<style>
.stApp{
    background: linear-gradient(120deg, #89f7fe, #66a6ff);
    font-family: "Poppins", sans-serif;
}
.topbar{
    width: 100%;
    padding: 14px 20px;
    background: #004aad;
    border-radius: 0 0 18px 18px;
    box-shadow: 0 6px 15px rgba(0,0,0,0.2);
    margin-bottom: 15px;
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    font-size: 1.1rem;
    font-weight: 800;
}
.topbar:before{
    content: "1 2 3 4 5 6 7 8 9 0";
    position: absolute;
    bottom: 5px;
    right: 18px;
    font-size: 1rem;
    color: rgba(255,255,255,0.2);
}
.topbar:after{
    content: "0 9 8 7 6 5 4 3 2 1";
    position: absolute;
    top: 5px;
    left: 18px;
    font-size: 1rem;
    color: rgba(255,255,255,0.2);
}
.main-container{
    background: rgba(255,255,255,0.85);
    backdrop-filter: blur(8px);
    border-radius: 18px;
    padding: 20px 25px;
    max-width: 900px;
    margin: auto;
    box-shadow: 0 6px 20px rgba(0,0,0,0.12);
}
.title{
    text-align: center;
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(90deg,#004aad,#00c6ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.desc{
    text-align: center;
    font-size: 1rem;
    color: #333;
    font-weight: 500;
    margin-bottom: 15px;
}
[data-testid="stFileUploader"] section div{
    background: linear-gradient(135deg,#00b4db,#0083b0) !important;
    border: none !important;
    color: #fff !important;
    border-radius: 10px !important;
    padding: 12px !important;
}
[data-testid="stFileUploader"] label{
    color: #fff !important;
    font-weight: 700 !important;
}
[data-testid="stRadio"] label{
    background: #004aad;
    color: #fff !important;
    padding: 5px 10px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.9rem;
    transition: 0.2s ease;
}
[data-testid="stRadio"] label:hover{
    background: #007bff;
}
.pred-box{
    background: linear-gradient(90deg,#00c6ff,#004aad);
    color: #fff;
    text-align: center;
    border-radius: 10px;
    padding: 10px;
    font-size: 1.4rem;
    font-weight: 700;
    margin-bottom: 10px;
}
.preview-img{
    max-width: 250px;
    border-radius: 10px;
    border: 2px solid #004aad;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="topbar">🖊️ Handwritten Digit Recognizer</div>', unsafe_allow_html=True)
st.markdown('<div class="main-container">', unsafe_allow_html=True)

st.markdown(
    '<h1 class="title">Handwritten Digit Recognizer</h1>'
    '<p class="desc">Upload a handwritten digit image, and our app instantly predicts it with accuracy and style.</p>',
    unsafe_allow_html=True
)

# --------- Preprocessing Function ----------
def preprocess_digit(image_np):
    # Invert if background is dark
    if np.mean(image_np) > 127:
        image_np = 255 - image_np

    # Thresholding for clarity
    _, img_thresh = cv2.threshold(image_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find bounding box and crop
    coords = cv2.findNonZero(img_thresh)
    x, y, w, h = cv2.boundingRect(coords)
    digit = img_thresh[y:y+h, x:x+w]

    # Resize while keeping aspect ratio
    aspect_ratio = w / h
    if aspect_ratio > 1:
        digit_resized = cv2.resize(digit, (20, int(20/aspect_ratio)))
    else:
        digit_resized = cv2.resize(digit, (int(20*aspect_ratio), 20))

    # Place digit in a 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_offset = (28 - digit_resized.shape[1]) // 2
    y_offset = (28 - digit_resized.shape[0]) // 2
    canvas[y_offset:y_offset+digit_resized.shape[0], x_offset:x_offset+digit_resized.shape[1]] = digit_resized

    return canvas / 255.0

# --------- Upload & Mode ----------
col1, col2 = st.columns([2, 1])
with col1:
    uploaded_file = st.file_uploader("", type=["png", "jpg", "jpeg"])
with col2:
    mode = st.radio("Mode", ("Single Digit", "Multiple Digits"), horizontal=True)

# --------- Prediction & Display ----------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    img_np = np.array(image)

    if mode == "Single Digit":
        processed_img = preprocess_digit(img_np)
        data = processed_img.reshape(1, 28, 28, 1)
        pred = np.argmax(model.predict(data), axis=1)[0]
        st.markdown(f'<div class="pred-box">Prediction: {pred}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1: st.image(img_np, caption="Uploaded Image", width=250)
        with c2: st.image(processed_img, caption="Preprocessed (28×28)", width=250)

    else:
        blurred = cv2.GaussianBlur(img_np, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        result_img = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        digits = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 6 and h > 6:
                roi = preprocess_digit(thresh[y:y+h, x:x+w])
                roi_input = roi.reshape(1, 28, 28, 1)
                d = np.argmax(model.predict(roi_input), axis=1)[0]
                digits.append((x, d))
                cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 153, 255), 2)
                cv2.putText(result_img, str(d), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 102, 204), 2)
        digits.sort(key=lambda z: z[0])
        result = "".join(str(d[1]) for d in digits)
        st.markdown(f'<div class="pred-box">Prediction: {result or "—"}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1: st.image(img_np, caption="Uploaded Image", width=250)
        with c2: st.image(result_img, caption="Detected Digits", width=250)

st.markdown("</div>", unsafe_allow_html=True)
