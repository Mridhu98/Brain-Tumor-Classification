import streamlit as st
import numpy as np
from tensorflow.keras.applications import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras import layers, models

# ----------------------------
# Load the trained model
# ----------------------------
def load_model():
    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    for layer in base_model.layers[-30:]:
        layer.trainable = True

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid")
    ])
    return model

model = load_model()

# Streamlit UI
st.title("🧠 Brain Tumor Detection (ResNet50 Model)")
st.write("Upload an MRI scan to classify as **Tumor** or **Healthy**.")

uploaded_file = st.file_uploader("Choose an MRI image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    # Show image
    st.image(uploaded_file, caption="Uploaded MRI", width=300)

    # Preprocess image
    img = load_img(uploaded_file, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Prediction
    pred = model.predict(img_array)[0][0]

    st.subheader("Prediction Result")

    if pred > 0.5:
        st.error(f"TUMOR detected (Probability: {pred:.2f})")
    else:
        st.success(f"HEALTHY (Probability: {1 - pred:.2f})")
