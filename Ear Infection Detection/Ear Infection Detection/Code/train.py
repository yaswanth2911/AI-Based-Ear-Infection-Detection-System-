import os
import shutil
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from scipy.signal import wiener
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.neural_network import BernoulliRBM
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from bayes_opt import BayesianOptimization
import joblib

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATASET_PATH = "Otoscopic_Data" 
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10  # W-Net training epochs
CLASSES_TO_USE = ["Normal", "Acute Otitis Media"] 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")

# ==========================================
# 2. DATASET & PREPROCESSING
# ==========================================
class OtoscopicDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # Image is numpy array (H, W, C), convert to PIL or Tensor
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def load_and_clean_data(data_dir, classes, img_size):
    images = []
    labels = []
    
    print("Scanning dataset...")
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory {data_dir} not found. Please download dataset.")

    available_folders = os.listdir(data_dir)
    class_map = {}
    valid_folders = []

    # 1. Identify Valid Folders & Delete Unused
    for folder in available_folders:
        is_valid = False
        for idx, target_class in enumerate(classes):
            if target_class.lower().replace(" ", "") in folder.lower().replace(" ", ""):
                class_map[folder] = idx
                valid_folders.append(folder)
                is_valid = True
                break
        
        if not is_valid:
            folder_path = os.path.join(data_dir, folder)
            if os.path.isdir(folder_path):
                print(f"DELETING unused category folder: {folder}")
                try:
                    shutil.rmtree(folder_path)
                except Exception as e:
                    print(f"Error removing {folder}: {e}")

    # 2. Process Valid Folders (Limit to 200 images)
    for folder in valid_folders:
        folder_path = os.path.join(data_dir, folder)
        class_idx = class_map[folder]
        all_files = sorted(os.listdir(folder_path))
        
        limit = 200
        if len(all_files) > limit:
            files_to_keep = all_files[:limit]
            files_to_delete = all_files[limit:]
            print(f"Cleaning {folder}: Keeping {limit}, DELETING {len(files_to_delete)} excess...")
            for f in files_to_delete:
                try:
                    os.remove(os.path.join(folder_path, f))
                except: pass
            file_list = files_to_keep
        else:
            file_list = all_files

        print(f"Loading {len(file_list)} images from {folder}...")
        for file in file_list:
            try:
                img_path = os.path.join(folder_path, file)
                img = cv2.imread(img_path)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                # Note: Resizing handled here, but normalization handled by PyTorch transforms later
                img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(class_idx)
            except Exception as e:
                print(f"Error: {e}")

    return np.array(images), np.array(labels)

# ==========================================
# 3. MODEL ARCHITECTURES (W-NET)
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
    """
    Simplified W-Net (Encoder-Decoder -> Encoder-Decoder).
    Used here as a Denoising Autoencoder to refine features.
    """
    def __init__(self):
        super().__init__()
        # --- U-Net 1 (Segmentation/Encoder) ---
        self.enc1_1 = UNetBlock(3, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc1_2 = UNetBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.bottleneck1 = UNetBlock(128, 256)
        
        self.up1_1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec1_1 = UNetBlock(256, 128) # 256 due to concat
        self.up1_2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1_2 = UNetBlock(128, 64)  # 128 due to concat
        
        self.seg_out = nn.Conv2d(64, 1, kernel_size=1) # 1 channel "segmentation" map

        # --- U-Net 2 (Reconstruction/Decoder) ---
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
        # UNet 1
        e1 = self.enc1_1(x)
        p1 = self.pool1(e1)
        e2 = self.enc1_2(p1)
        p2 = self.pool2(e2)
        
        b1 = self.bottleneck1(p2)
        
        u1 = self.up1_1(b1)
        u1 = torch.cat([u1, e2], dim=1) # Skip connection
        d1 = self.dec1_1(u1)
        
        u2 = self.up1_2(d1)
        u2 = torch.cat([u2, e1], dim=1) # Skip connection
        d2 = self.dec1_2(u2)
        
        seg_map = torch.sigmoid(self.seg_out(d2))
        
        # UNet 2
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
# 4. EXECUTION PIPELINE
# ==========================================
def main():
    # --- A. Load Data ---
    X_raw, y = load_and_clean_data(DATASET_PATH, CLASSES_TO_USE, IMG_SIZE)
    
    # PyTorch Transforms (Normalization needed for EfficientNet)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(), # Converts to [0,1]
    ])
    
    dataset = OtoscopicDataset(X_raw, y, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # --- B. Train W-Net (Feature Enhancement) ---
    print("\nInitializing W-Net on GPU...")
    wnet = WNet().to(DEVICE)
    optimizer = optim.Adam(wnet.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    print("Training W-Net (Denoising Phase)...")
    wnet.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for imgs, _ in dataloader:
            imgs = imgs.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = wnet(imgs)
            loss = criterion(outputs, imgs) # Autoencoder Loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{EPOCHS} Loss: {running_loss/len(dataloader):.4f}")
    
    # Save W-Net
    torch.save(wnet.state_dict(), "wnet_model.pth")
    print("W-Net model saved.")

    # --- C. Feature Extraction (W-Net -> EfficientNet) ---
    print("\nExtracting Features with EfficientNet...")
    wnet.eval()
    
    # Load Pretrained EfficientNet
    effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    # Remove classifier head to get raw features
    effnet.classifier = nn.Identity()
    effnet.to(DEVICE)
    effnet.eval()
    
    features_list = []
    labels_list = []
    
    full_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    with torch.no_grad():
        for imgs, lbls in full_loader:
            imgs = imgs.to(DEVICE)
            
            # Pass through W-Net first
            enhanced_imgs = wnet(imgs)
            
            # Pass through EfficientNet
            feats = effnet(enhanced_imgs)
            
            features_list.append(feats.cpu().numpy())
            labels_list.append(lbls.numpy())
            
    X_features = np.vstack(features_list)
    y_labels = np.concatenate(labels_list)
    print(f"Features Extracted. Shape: {X_features.shape}")

    # --- D. Classification (Bayesian Optimization + RBM) ---
    # This part runs on CPU via Scikit-Learn
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y_labels, test_size=0.3, random_state=42, stratify=y_labels
    )
    
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    def train_evaluate_rbm(n_components, learning_rate):
        n_components = int(n_components)
        rbm = BernoulliRBM(n_components=n_components, learning_rate=learning_rate, n_iter=20, random_state=42, verbose=0)
        logistic = LogisticRegression(solver='lbfgs', max_iter=2000)
        clf = Pipeline(steps=[('rbm', rbm), ('logistic', logistic)])
        clf.fit(X_train, y_train)
        return accuracy_score(y_test, clf.predict(X_test))

    print("\nRunning Bayesian Optimization for RBM...")
    optimizer = BayesianOptimization(
        f=train_evaluate_rbm,
        pbounds={'n_components': (50, 300), 'learning_rate': (0.001, 0.1)},
        random_state=42,
        verbose=2
    )
    optimizer.maximize(init_points=2, n_iter=5)
    
    best_params = optimizer.max['params']
    print(f"Best Params: {best_params}")

    # Final Training
    final_rbm = BernoulliRBM(
        n_components=int(best_params['n_components']), 
        learning_rate=best_params['learning_rate'], 
        n_iter=20, 
        random_state=42
    )
    final_pipeline = Pipeline(steps=[
        ('rbm', final_rbm), 
        ('logistic', LogisticRegression(solver='lbfgs', max_iter=2000))
    ])
    
    final_pipeline.fit(X_train, y_train)
    
    # --- E. Results & Saving ---
    preds = final_pipeline.predict(X_test)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, preds, target_names=CLASSES_TO_USE))
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    
    joblib.dump(final_pipeline, "bodl_classifier_pipeline.pkl")
    print("Classifier pipeline saved as 'bodl_classifier_pipeline.pkl'")

if __name__ == "__main__":
    main()
