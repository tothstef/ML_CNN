import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ------------------ Model ------------------
def load_model():
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Zmena classifier vrstvy na 8 tried
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, 8)

    # Načítanie natrenovaných váh
    model.load_state_dict(torch.load("saved_models/best_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# ------------------ Transformácie ------------------
class ResizeWithPadding:
    def __init__(self, size):
        self.size = size

    def __call__(self, img):
        w, h = img.size
        scale = self.size / max(w, h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.BILINEAR)
        new_img = Image.new("RGB", (self.size, self.size))
        paste_x = (self.size - new_w) // 2
        paste_y = (self.size - new_h) // 2
        new_img.paste(img, (paste_x, paste_y))
        return new_img

transform = transforms.Compose([
    ResizeWithPadding(224),
    transforms.ToTensor()
])

def preprocess_image(image: Image.Image):
    return transform(image).unsqueeze(0)  # pridanie batch dimenzie

# ------------------ Predikcia ------------------
# Názvy tried (uprav podľa tvojho datasetu)
class_names = ["basal_cell_carcinoma","benign_keratosis","healthy","hfmd","melanocytic_nevi","melanoma","monkeypox","other"]

def predict(image: Image.Image, model, class_names):
    img_tensor = preprocess_image(image)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probs, 1)
        predicted_class = class_names[predicted_idx.item()]
        return predicted_class, confidence.item()

# ------------------ Streamlit UI ------------------
st.title("Skin Disease Classifier")
st.write("Upload an image and the model will classify it.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")  # zabezpečiť RGB
    st.image(image, caption="Uploaded Image", use_container_width=True)

    predicted_class, confidence = predict(image, model, class_names)

    st.markdown(f"**Predicted Class:** {predicted_class}")
    st.markdown(f"**Confidence:** {confidence*100:.2f}%")
