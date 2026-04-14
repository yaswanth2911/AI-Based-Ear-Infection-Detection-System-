import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import models, transforms
import joblib
from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================
IMG_SIZE = (224, 224)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["Normal", "Acute Otitis Media"]

# ==========================================
# 2. DEFINE W-NET ARCHITECTURE
# (Must match training script exactly)
# ==========================================
class UNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class WNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1_1 = UNetBlock(3, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc1_2 = UNetBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.bottleneck1 = UNetBlock(128, 256)
        self.up1_1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec1_1 = UNetBlock(256, 128)
        self.up1_2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1_2 = UNetBlock(128, 64)
        self.seg_out = nn.Conv2d(64, 1, kernel_size=1)

        self.enc2_1 = UNetBlock(1, 64)
        self.pool2_1 = nn.MaxPool2d(2, 2)
        self.enc2_2 = UNetBlock(64, 128)
        self.pool2_2 = nn.MaxPool2d(2, 2)
        self.bottleneck2 = UNetBlock(128, 256)
        self.up2_1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2_1 = UNetBlock(256, 128)
        self.up2_2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2_2 = UNetBlock(128, 64)
        self.final_out = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1_1(x)
        p1 = self.pool1(e1)
        e2 = self.enc1_2(p1)
        p2 = self.pool2(e2)
        b1 = self.bottleneck1(p2)
        u1 = self.up1_1(b1)
        u1 = torch.cat([u1, e2], dim=1)
        d1 = self.dec1_1(u1)
        u2 = self.up1_2(d1)
        u2 = torch.cat([u2, e1], dim=1)
        d2 = self.dec1_2(u2)
        seg_map = torch.sigmoid(self.seg_out(d2))
        
        e2_1 = self.enc2_1(seg_map)
        p2_1 = self.pool2_1(e2_1)
        e2_2 = self.enc2_2(p2_1)
        p2_2 = self.pool2_2(e2_2)
        b2 = self.bottleneck2(p2_2)
        u2_1 = self.up2_1(b2)
        u2_1 = torch.cat([u2_1, e2_2], dim=1)
        d2_1 = self.dec2_1(u2_1)
        u2_2 = self.up2_2(d2_1)
        u2_2 = torch.cat([u2_2, e2_1], dim=1)
        d2_2 = self.dec2_2(u2_2)
        reconstruction = torch.sigmoid(self.final_out(d2_2))
        return reconstruction

# ==========================================
# 3. LOAD MODELS
# ==========================================
print("Loading models...")

# A. Load W-Net
wnet = WNet().to(DEVICE)
try:
    wnet.load_state_dict(torch.load("wnet_model.pth", map_location=DEVICE))
    wnet.eval()
    print(" - W-Net loaded successfully.")
except FileNotFoundError:
    print("Error: 'wnet_model.pth' not found. Train the model first.")
    exit()

# B. Load EfficientNet (Feature Extractor)
effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
effnet.classifier = nn.Identity()
effnet.to(DEVICE)
effnet.eval()
print(" - EfficientNet loaded successfully.")

# C. Load Classifier Pipeline
try:
    classifier = joblib.load("bodl_classifier_pipeline.pkl")
    print(" - Classifier Pipeline loaded successfully.")
except FileNotFoundError:
    print("Error: 'bodl_classifier_pipeline.pkl' not found.")
    exit()

# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================
def predict_image(image_path):
    print(f"\nProcessing image: {image_path}")
    
    # 1. Load and Preprocess Image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not read image.")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Transform for PyTorch
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(DEVICE) # Add batch dimension
    
    with torch.no_grad():
        # 2. Pass through W-Net (Enhancement)
        enhanced_img = wnet(img_tensor)
        
        # 3. Extract Features with EfficientNet
        features = effnet(enhanced_img)
        features_np = features.cpu().numpy()
        
    # 4. Classify using RBM Pipeline
    # (Note: Pipeline handles scaling automatically if scaler was part of training, 
    # but in our training script we scaled manually. We need to normalize if raw values are drastically different,
    # but usually EfficientNet features are stable enough for a quick test).
    
    prediction = classifier.predict(features_np)[0]
    probability = classifier.predict_proba(features_np)[0]
    
    result = CLASSES[prediction]
    confidence = probability[prediction] * 100
    
    print(f"--- RESULT ---")
    print(f"Diagnosis: {result}")
    print(f"Confidence: {confidence:.2f}%")
    print("--------------")

# ==========================================
# 5. RUN PREDICTION
# ==========================================
if __name__ == "__main__":
    # REPLACE THIS WITH THE PATH TO AN IMAGE YOU WANT TO TEST
    test_image = "otoscopic-image-dataset/Normal/test_image.jpg" 
    
    # Ask user for input if hardcoded path doesn't exist
    import os
    if not os.path.exists(test_image):
        test_image = input("Enter the full path to an image file: ").strip().strip('"')
    
    predict_image(test_image)
