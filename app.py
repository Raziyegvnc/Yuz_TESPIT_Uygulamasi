import streamlit as st
import cv2
import numpy as np
from PIL import Image

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

st.title("📷 Yüz Tespiti (Face Detection) Uygulaması")
st.write("Bir fotoğraf yükle, uygulama içindeki yüzleri otomatik olarak tespit etsin.")

uploaded_file = st.file_uploader("Bir fotoğraf yükleyin...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image.convert('RGB'))

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
    gray, 
    scaleFactor=1.05,    
    minNeighbors=3,    
    minSize=(30, 30)    
)

    for (x, y, w, h) in faces:
        cv2.rectangle(img_array, (x, y), (x + w, y + h), (0, 255, 0), 3)

    st.write(f"🔍 Tespit Edilen Yüz Sayısı: {len(faces)}")
    st.image(img_array)