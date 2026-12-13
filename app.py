
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Детектор ИИ-фото",
    page_icon="🔍",
    layout="centered"
)

# Оформление сайта
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101426, #20294a);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 5px;
}
.subtitle {
    text-align: center;
    color: #b9c3df !important;
    font-size: 17px;
    margin-bottom: 30px;
}
.result-card {
    background: #222e4d;
    border: 1px solid #46577f;
    border-radius: 18px;
    padding: 24px;
    text-align: center;
    margin-top: 20px;
}
.note {
    background: #29314b;
    border-radius: 12px;
    padding: 15px;
    color: #cbd5ed;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# Заголовок
st.markdown(
    '<div class="main-title">🔍 Детектор ИИ-фото</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Проверь, похоже ли изображение на созданное искусственным интеллектом</div>',
    unsafe_allow_html=True
)

# Подготовка изображения
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# Загрузка модели
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    weights_path = Path(__file__).parent / "ai_detector.pth"
    state = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()
    return model

# Загрузка фотографии
st.markdown("### 📸 Загрузите фотографию")

uploaded_file = st.file_uploader(
    "Выберите изображение на компьютере",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Загруженное изображение",
        use_container_width=True
    )

    if st.button("🔍 Проверить изображение", use_container_width=True):
        try:
            model = load_model()
            image_tensor = transform(image).unsqueeze(0)

            with torch.inference_mode():
                outputs = model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)[0]

            fake_percent = probabilities[0].item() * 100
            real_percent = probabilities[1].item() * 100

            if fake_percent > real_percent:
                result = "🤖 Похоже на изображение ИИ"
                score = fake_percent
            else:
                result = "📷 Похоже на настоящее фото"
                score = real_percent

            st.markdown(
                f'<div class="result-card">'
                f'<h2>{result}</h2>'
                f'<h1>{score:.1f}%</h1>'
                f'<p>Оценка модели</p>'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown("### 📊 Результаты анализа")
            st.progress(fake_percent / 100)
            st.write(f"🤖 Оценка ИИ: **{fake_percent:.1f}%**")

            st.progress(real_percent / 100)
            st.write(f"📷 Оценка настоящего фото: **{real_percent:.1f}%**")

        except FileNotFoundError:
            st.error("Не найден файл ai_detector.pth. Проверьте, что он лежит рядом с app.py.")
        except Exception as error:
            st.error(f"Не удалось обработать изображение: {error}")

st.divider()

st.markdown("""
<div class="note">
<strong>ℹ️ Важно:</strong> Это учебный проект. Нейросеть обучена на наборе CIFAKE.
Проценты показывают оценку модели, а не гарантированную вероятность подлинности.
На фотографиях, отличающихся от обучающих данных, точность может быть ниже.
</div>
""", unsafe_allow_html=True)

st.markdown(
    "<p style='text-align:center; color:#9daacb !important;'>"
    "Школьный проект · Детектор ИИ-фото"
    "</p>",
    unsafe_allow_html=True
)
