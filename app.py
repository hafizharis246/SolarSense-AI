
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json

st.set_page_config(page_title="SolarSense AI", page_icon="☀️", layout="centered")
st.title("☀️ SolarSense AI")
st.subheader("AI-Powered Solar Panel Inspection Assistant")
st.write("Upload a solar-panel image to screen its visible surface condition.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "solarsense_ai_model.pth"

@st.cache_resource
def load_model():
    package = torch.load(MODEL_PATH, map_location=DEVICE)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(package["class_names"]))
    model.load_state_dict(package["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
    return model, package

model, package = load_model()
CLASS_NAMES = package["class_names"]
IMAGE_SIZE = package["image_size"]
MEAN = package["imagenet_mean"]
STD = package["imagenet_std"]

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]

    pred_idx = probs.argmax().item()
    pred_class = CLASS_NAMES[pred_idx]
    confidence = probs[pred_idx].item()

    st.success(f"Prediction: **{pred_class}**  (Confidence: {confidence:.2%})")

    st.write("### Class Probabilities")
    for i, cname in enumerate(CLASS_NAMES):
        st.progress(float(probs[i].item()), text=f"{cname}: {probs[i].item():.2%}")

    suggestions = {
        "Clean": "Panel looks clean. Routine monitoring is enough.",
        "Dusty": "Panel appears dusty. Schedule cleaning to maintain efficiency.",
        "Visibly_Damaged": "Visible damage detected. Arrange a professional inspection.",
    }
    st.info(suggestions.get(pred_class, "Monitor panel condition regularly."))
