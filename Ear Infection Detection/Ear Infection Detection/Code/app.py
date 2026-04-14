import os
import io
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import joblib
from flask import Flask, render_template, request, redirect, url_for, flash, abort
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

# ==========================================
# 1. CONFIGURATION
# ==========================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# AI Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = (224, 224)
CLASSES = ["Normal", "Acute Otitis Media"]

# ==========================================
# 2. DATABASE MODELS
# ==========================================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ==========================================
# 3. AI MODEL DEFINITIONS (Must match training)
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
# 4. LOAD MODELS
# ==========================================
print("Loading AI Models...")
try:
    # Load W-Net
    wnet = WNet().to(DEVICE)
    wnet.load_state_dict(torch.load("wnet_model.pth", map_location=DEVICE))
    wnet.eval()
    
    # Load EfficientNet
    effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    effnet.classifier = nn.Identity()
    effnet.to(DEVICE)
    effnet.eval()
    
    # Load Classifier
    classifier_pipeline = joblib.load("bodl_classifier_pipeline.pkl")
    print("AI Models Loaded Successfully.")
except Exception as e:
    print(f"Warning: Could not load models. Prediction will fail. Error: {e}")
    wnet = None

# ==========================================
# 5. ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/info')
def info():
    return render_template('infection_info.html')

@app.route('/paper')
def paper():
    return render_template('paper_info.html')

@app.route('/training-simulation')
def training_simulation():
    return render_template('train.html')

# --- Authentication ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('index'))
        flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'warning')
            return redirect(url_for('register'))
        
        # Simple rule: If username is 'admin', make them admin
        is_admin = (username.lower() == 'admin')
        
        new_user = User(username=username, password=generate_password_hash(password, method='scrypt'), is_admin=is_admin)
        db.session.add(new_user)
        db.session.commit()
        
        login_user(new_user)
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

# --- Admin ---
@app.route('/admin')
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        abort(403)
    users = User.query.all()
    return render_template('admin_dashboard.html', users=users)

@app.route('/admin/delete/<int:user_id>')
@login_required
def delete_user(user_id):
    if not current_user.is_admin:
        abort(403)
    user = User.query.get(user_id)
    if user:
        db.session.delete(user)
        db.session.commit()
        flash('User deleted successfully', 'success')
    return redirect(url_for('admin_dashboard'))

# --- Prediction ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    result = None
    confidence = None
    filename = None
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            if wnet is None:
                flash('Models not loaded. Cannot predict.', 'danger')
                return redirect(request.url)

            # Save file temporarily for display
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # --- AI INFERENCE START ---
            try:
                # 1. Read Image
                img = cv2.imread(filepath)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # 2. Transform
                transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize(IMG_SIZE),
                    transforms.ToTensor(),
                ])
                img_tensor = transform(img).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    # 3. W-Net
                    enhanced = wnet(img_tensor)
                    # 4. EfficientNet
                    feats = effnet(enhanced).cpu().numpy()
                
                # 5. Classifier
                pred_idx = classifier_pipeline.predict(feats)[0]
                probs = classifier_pipeline.predict_proba(feats)[0]
                
                result = CLASSES[pred_idx]
                confidence = round(probs[pred_idx] * 100, 2)
                
            except Exception as e:
                flash(f'Error during prediction: {str(e)}', 'danger')
            # --- AI INFERENCE END ---

    return render_template('predict.html', result=result, confidence=confidence, filename=filename)

if __name__ == '__main__':
    with app.app_context():
        db.create_all() # Create tables if not exist
    app.run(debug=True)
