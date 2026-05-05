"""
HSI Brain Tumor Segmentation Demo
Proposal Defense — Accuracy vs Latency Tradeoff

Compares SpectralMLP vs HybridSN on Indian Pines dataset.
"""

import time
import numpy as np
import scipy.io as sio
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import recall_score, accuracy_score, f1_score

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="HSI Segmentation Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# STYLING
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
}

.stApp {
    background: #0a0e1a;
    color: #e8eaf0;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
}

.metric-card {
    background: linear-gradient(135deg, #111827 0%, #1a2235 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00d4ff, #0066ff);
}

.metric-card.orange::before {
    background: linear-gradient(90deg, #ff8c00, #ff4500);
}

.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    color: #00d4ff;
    line-height: 1;
    margin: 8px 0 4px;
}

.metric-value.orange { color: #ff8c00; }

.metric-label {
    font-size: 0.75rem;
    color: #6b7a99;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    font-weight: 600;
}

.metric-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #3d5a80;
    margin-top: 6px;
}

.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    color: #3d5a80;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid #1e3a5f;
}

.model-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}

.badge-mlp {
    background: rgba(0, 212, 255, 0.15);
    border: 1px solid #00d4ff;
    color: #00d4ff;
}

.badge-hybridsn {
    background: rgba(255, 140, 0, 0.15);
    border: 1px solid #ff8c00;
    color: #ff8c00;
}

.winner-tag {
    background: rgba(0, 255, 136, 0.15);
    border: 1px solid #00ff88;
    color: #00ff88;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.65rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    letter-spacing: 0.1em;
    margin-left: 8px;
}

.stButton > button {
    background: linear-gradient(135deg, #0066ff, #00d4ff) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    padding: 12px 32px !important;
    font-size: 1rem !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s !important;
    width: 100% !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(0, 102, 255, 0.4) !important;
}

.stRadio > div {
    gap: 12px;
}

.plot-container {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 4px;
    overflow: hidden;
}

div[data-testid="stSidebar"] {
    background: #080c18 !important;
    border-right: 1px solid #1e3a5f;
}

.stSelectbox label, .stRadio label {
    color: #6b7a99 !important;
    font-size: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.12em !important;
    font-weight: 600 !important;
}

hr {
    border-color: #1e3a5f !important;
}

.latency-bar-bg {
    background: #1a2235;
    border-radius: 4px;
    height: 8px;
    margin-top: 8px;
    overflow: hidden;
}

.latency-bar-fill {
    height: 100%;
    border-radius: 4px;
    background: linear-gradient(90deg, #00d4ff, #0066ff);
}

.latency-bar-fill.orange {
    background: linear-gradient(90deg, #ff8c00, #ff4500);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
INDIAN_PINES_CLASSES = [
    '', 'Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn',
    'Grass-pasture', 'Grass-trees', 'Grass-pasture-mowed',
    'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
    'Soybean-clean', 'Wheat', 'Woods',
    'Buildings-Grass-Trees', 'Stone-Steel-Towers'
]

N_PCA       = 15
PATCH_SIZE  = 25
NUM_CLASSES = 16
BATCH_SIZE  = 512

# Spectral color palette matching spectral.spy_colors closely
SPY_COLORS = np.array([
    [0,   0,   0  ],  # 0  background
    [147, 67,  46 ],  # 1
    [0,   0,   255],  # 2
    [255, 100, 0  ],  # 3
    [0,   255, 123],  # 4
    [164, 75,  155],  # 5
    [101, 174, 255],  # 6
    [118, 254, 172],  # 7
    [60,  91,  112],  # 8
    [255, 255, 0  ],  # 9
    [255, 255, 125],  # 10
    [255, 0,   255],  # 11
    [100, 0,   255],  # 12
    [0,   172, 254],  # 13
    [0,   255, 0  ],  # 14
    [171, 175, 80 ],  # 15
    [101, 193, 60 ],  # 16
], dtype=np.float32) / 255.0

# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
class PixelSet(Dataset):
    def __init__(self, data, labels, is_pred=False):
        """
        Args:
            data (np.ndarray):   PCA-reduced image (H, W, C)
            labels (np.ndarray): Label map (H, W)
            is_pred (bool):      If True, return all pixels without labels
        """
        self.is_pred = is_pred

        H, W, C = data.shape
        data_flat   = data.reshape(-1, C).astype(np.float32)  # (H*W, C)
        labels_flat = labels.reshape(-1).astype(np.int64)     # (H*W,)

        if is_pred:
            self.pixels = data_flat
        else:
            mask = labels_flat != 0
            self.pixels = data_flat[mask]
            self.labels = labels_flat[mask] - 1

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, idx):
        if self.is_pred:
            return torch.from_numpy(self.pixels[idx])

        return (
            torch.from_numpy(self.pixels[idx]),
            self.labels[idx]
        )


class PatchSet(Dataset):
    """ Generate 3D patch from hyperspectral dataset """
    def __init__(self, data, gt, patch_size, is_pred=False):
        """
        Args:
            data: 3D hyperspectral image
            gt: 2D array of labels
            patch_size: int, size of the 3D patch
            is_pred: bool, create data without label for prediction (default False) 

        """
        super(PatchSet, self).__init__()
        self.is_pred = is_pred
        self.patch_size = patch_size
        p = self.patch_size // 2
        self.data = np.pad(data,((p,p),(p,p),(0,0)),'constant',constant_values = 0)
        if is_pred:
            gt = np.ones_like(gt)
        self.label = np.pad(gt,(p,p),'constant',constant_values = 0)
        x_pos, y_pos = np.nonzero(gt)
        x_pos, y_pos = x_pos + p, y_pos + p   ##indices after padding
        self.indices = np.array([(x,y) for x,y in zip(x_pos, y_pos)])
        if not is_pred:
            np.random.shuffle(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.indices[i]
        x1, y1 = x - self.patch_size // 2, y - self.patch_size // 2
        x2, y2 = x1 + self.patch_size, y1 + self.patch_size
        data = self.data[x1:x2, y1:y2]
        label = self.label[x, y]
        data = np.asarray(data, dtype='float32').transpose((2, 0, 1))
        label = np.asarray(label, dtype='int64')
        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        if self.is_pred:
            return data
        else: return data, label

class SpectralMLP(nn.Module):
    def __init__(self, in_chs, class_nums, dropout=0.4):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(in_chs, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(128, class_nums)
        )

    def forward(self, X):
        """
        Args:
            X (Tensor): (batch, C) — pixel spectrum directly from PixelSet
        Returns:
            out (Tensor): (batch, num_classes)
        """
        return self.model(X)


class HybridSN(nn.Module):
    def __init__(self, in_chs, patch_size, class_nums):
        super().__init__()
        self.in_chs = in_chs
        self.patch_size = patch_size
        self.conv1 = nn.Sequential(
                    nn.Conv3d(in_channels=1,out_channels=8,kernel_size=(7, 3, 3)),
                    nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(
                    nn.Conv3d(in_channels=8,out_channels=16,kernel_size=(5, 3, 3)),
                    nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(
                    nn.Conv3d(in_channels=16,out_channels=32,kernel_size=(3, 3, 3)),
                    nn.ReLU(inplace=True))
        
        self.x1_shape = self.get_shape_after_3dconv()
        # print(self.x1_shape)
        self.conv4 = nn.Sequential(
                    nn.Conv2d(in_channels=self.x1_shape[1]*self.x1_shape[2],out_channels=64,kernel_size=(3, 3)),
                    nn.ReLU(inplace=True))
        self.x2_shape = self.get_shape_after_2dconv()
        # print(self.x2_shape)
        self.dense1 = nn.Sequential(
                    nn.Linear(self.x2_shape,256),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=0.4))
        
        self.dense2 = nn.Sequential(
                    nn.Linear(256,128),
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=0.4))
        
        self.dense3 = nn.Sequential(
                    nn.Linear(128,class_nums)
                   )
    
    def get_shape_after_2dconv(self):
        x = torch.zeros((1, self.x1_shape[1]*self.x1_shape[2], self.x1_shape[3], self.x1_shape[4]))
        with torch.no_grad():
            x = self.conv4(x)

        return x.shape[1]*x.shape[2]*x.shape[3]
    
    def get_shape_after_3dconv(self):
        x = torch.zeros((1, 1, self.in_chs, self.patch_size, self.patch_size))
        with torch.no_grad():
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
        return x.shape
    
    def forward(self, X):
        X = X.unsqueeze(1)
        x = self.conv1(X)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.shape[0],x.shape[1]*x.shape[2],x.shape[3],x.shape[4])
        # print(x.shape)
        x = self.conv4(x)
        x = x.contiguous().view(x.shape[0], -1)
        # print(x.shape)
        x = self.dense1(x)
        x = self.dense2(x)
        out = self.dense3(x)
        return out

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
@st.cache_data
def load_and_preprocess():
    data   = np.load('data/indian_pines/data.npy').astype(np.float32)
    labels = np.load('data/indian_pines/gt.npy').astype(np.int64)

    H, W, B = data.shape
    X_flat  = data.reshape(-1, B)

    # ── HybridSN: raw data → PCA only (no scaler) ──
    pca_hsn   = PCA(n_components=N_PCA, whiten=True)
    X_pca_hsn = pca_hsn.fit_transform(X_flat).reshape(H, W, N_PCA).astype(np.float32)

    # ── SpectralMLP: MinMaxScaler → PCA ──
    scaler    = MinMaxScaler()
    X_scaled  = scaler.fit_transform(X_flat)
    pca_mlp   = PCA(n_components=N_PCA, whiten=True)
    X_pca_mlp = pca_mlp.fit_transform(X_scaled).reshape(H, W, N_PCA).astype(np.float32)

    return X_pca_hsn, X_pca_mlp, labels


def labels_to_rgb(label_map):
    """Convert integer label map to RGB image using spy_colors."""
    H, W = label_map.shape
    rgb  = SPY_COLORS[label_map.clip(0, len(SPY_COLORS)-1)]
    return rgb  # (H, W, 3)


def make_legend_handles(num_classes=NUM_CLASSES):
    return [
        mpatches.Patch(color=SPY_COLORS[c], label=f"{c}: {INDIAN_PINES_CLASSES[c]}")
        for c in range(1, num_classes + 1)
    ]


@st.cache_resource
def load_model(model_name, model_path):
    """Load and cache model weights."""
    device = torch.device('cpu')
    if model_name == "SpectralMLP":
        model = SpectralMLP(N_PCA, NUM_CLASSES)
    else:
        model = HybridSN(N_PCA, PATCH_SIZE, NUM_CLASSES)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model, True
    except Exception as e:
        return None, str(e)


# def run_inference(model, model_name, pca_data, labels):
#     """Run inference and return pred_map + timing."""
#     device = torch.device('cpu')

#     if model_name == "SpectralMLP":
#         dataset = PixelSet(pca_data, labels, is_pred=True)
#     else:
#         dataset = PatchSet(pca_data, labels, PATCH_SIZE, is_pred=True)

#     loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

#     # Warmup
#     with torch.no_grad():
#         warmup = next(iter(loader)).to(device)
#         _ = model(warmup)

#     all_preds = []
#     start = time.perf_counter()

#     with torch.no_grad():
#         for batch in loader:
#             batch = batch.to(device)
#             out   = model(batch)

#             _, pred = torch.max(out, dim=1)
#             all_preds.extend(pred.cpu().numpy())

#     elapsed_ms = (time.perf_counter() - start) * 1000

#     H, W   = labels.shape
#     pred_map = (np.array(all_preds, dtype=np.uint8) + 1).reshape(H, W)
#     return pred_map, elapsed_ms


def run_inference(model, model_name, pca_data, labels):
    device = torch.device('cpu')
    H, W   = labels.shape

    if model_name == "SpectralMLP":
        dataset = PixelSet(pca_data, labels, is_pred=True)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        with torch.no_grad():
            _ = model(next(iter(loader)).to(device))  # warmup

        all_preds = []
        start = time.perf_counter()
        with torch.no_grad():
            for batch in loader:
                out = model(batch.to(device))
                _, pred = torch.max(out, dim=1)
                all_preds.extend(pred.cpu().numpy())
        elapsed_ms = (time.perf_counter() - start) * 1000

        # PixelSet iterates ALL H*W pixels — safe to reshape directly
        pred_map = (np.array(all_preds, dtype=np.uint8) + 1).reshape(H, W)

    else:  # HybridSN
        dataset = PatchSet(pca_hsn, labels, PATCH_SIZE, is_pred=True)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        with torch.no_grad():
            _ = model(next(iter(loader)).to(device))  # warmup

        all_preds = []
        start = time.perf_counter()
        with torch.no_grad():
            for batch in loader:
                out = model(batch.to(device))
                _, pred = torch.max(out, dim=1)
                all_preds.extend(pred.cpu().numpy())
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Verify count matches
        print(f"Predictions: {len(all_preds)}, Expected: {H*W}")

        # indices are in padded coords — subtract radius to get original coords
        # then sort by (orig_x, orig_y) to ensure row-major order
        radius = PATCH_SIZE // 2
        orig_coords = [(px - radius, py - radius) for px, py in dataset.indices]

        pred_map = np.zeros(H * W, dtype=np.uint8)
        for i, (ox, oy) in enumerate(orig_coords):
            if 0 <= ox < H and 0 <= oy < W:
                pred_map[ox * W + oy] = all_preds[i] + 1
        pred_map = pred_map.reshape(H, W)

        print(f"Unique pred values: {np.unique(np.array(all_preds))}")
        print(f"Unique pred_map values: {np.unique(pred_map)}")

    return pred_map, elapsed_ms

def compute_metrics(pred_map, labels):
    mask   = labels != 0
    y_true = labels[mask].ravel() - 1
    y_pred = pred_map[mask].ravel() - 1
    y_pred = np.clip(y_pred, 0, NUM_CLASSES - 1)

    oa      = accuracy_score(y_true, y_pred)
    recall  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1      = f1_score(y_true, y_pred, average='macro', zero_division=0)
    per_cls = recall_score(y_true, y_pred, average=None, zero_division=0, labels=list(range(NUM_CLASSES)))
    per_acc = []
    for c in range(NUM_CLASSES):
        mask_c = y_true == c
        if mask_c.sum() == 0:
            per_acc.append(0.0)
        else:
            per_acc.append((y_pred[mask_c] == c).mean())

    return {
        "oa": oa, "recall": recall, "f1": f1,
        "per_class_recall": per_cls,
        "per_class_acc": np.array(per_acc)
    }


def plot_label_map(label_map, title, figsize=(5, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor('#111827')
    ax.set_facecolor('#111827')
    rgb = labels_to_rgb(label_map)
    ax.imshow(rgb)
    ax.set_title(title, color='#e8eaf0', fontsize=11, fontweight='bold', pad=8)
    ax.axis('off')
    plt.tight_layout(pad=0.5)
    return fig


def plot_bar_chart(values, title, color, ylabel="Score"):
    labels = [INDIAN_PINES_CLASSES[i+1] for i in range(NUM_CLASSES)]
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor('#111827')
    ax.set_facecolor('#111827')

    bars = ax.bar(range(NUM_CLASSES), values, color=color, alpha=0.85, width=0.7, zorder=3)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', va='bottom',
                fontsize=7, color='#6b7a99', fontfamily='monospace')

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8, color='#6b7a99')
    ax.set_ylabel(ylabel, color='#6b7a99', fontsize=9)
    ax.set_title(title, color='#e8eaf0', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.tick_params(colors='#3d5a80')
    ax.spines[:].set_color('#1e3a5f')
    ax.yaxis.grid(True, color='#1e3a5f', linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 HSI Demo")
    st.markdown('<div class="section-header">Configuration</div>', unsafe_allow_html=True)

    model_choice = st.radio(
        "Select Model",
        ["SpectralMLP", "HybridSN"],
        help="SpectralMLP: pixel-wise MLP (~100K params)\nHybridSN: 3D-2D CNN (~4.8M params)"
    )

    st.markdown("---")
    st.markdown('<div class="section-header">Model Weights</div>', unsafe_allow_html=True)

    if model_choice == "SpectralMLP":
        default_path = "results/indian_pines/CE/best_model.pth"
    else:
        default_path = "results/indian_pines/hybridsn/best_model.pth"

    model_path = st.text_input("Model .pth path", value=default_path)

    st.markdown("---")
    st.markdown('<div class="section-header">Dataset</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:0.75rem; color:#3d5a80; line-height:1.6;'>
    📡 Indian Pines (AVIRIS)<br>
    145×145 pixels · 200 bands<br>
    16 classes · PCA→15 components
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    run_btn = st.button("▶  Run Inference")


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
col_title, col_badge = st.columns([3, 1])
with col_title:
    st.markdown("## HSI Brain Tumor Segmentation")
    st.markdown(
        '<p style="color:#3d5a80; font-size:0.85rem; margin-top:-12px;">'
        'Accuracy–Latency Tradeoff · Indian Pines Proxy Dataset · Proposal Defense PoC'
        '</p>', unsafe_allow_html=True
    )
with col_badge:
    badge_cls = "badge-mlp" if model_choice == "SpectralMLP" else "badge-hybridsn"
    st.markdown(
        f'<div style="margin-top:16px; text-align:right;">'
        f'<span class="model-badge {badge_cls}">{model_choice}</span>'
        f'</div>', unsafe_allow_html=True
    )

st.markdown("---")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner("Loading Indian Pines dataset..."):
    try:
        pca_hsn, pca_mlp, labels = load_and_preprocess()
        data_loaded = True
    except Exception as e:
        st.error(f"❌ Could not load dataset: {e}")
        st.info("Place `Indian_pines_corrected.mat` and `Indian_pines_gt.mat` in `data/indian_pines/`")
        data_loaded = False

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
if data_loaded:

    # ── Ground truth always visible ──
    gt_masked = labels  # show full ground truth

    # ── Session state for results ──
    if "results" not in st.session_state:
        st.session_state.results = {}

    # ── Run inference ──
    if run_btn:
        model, status = load_model(model_choice, model_path)
        if model is None:
            st.error(f"❌ Could not load model weights: {status}")
        else:
            input_data = pca_mlp if model_choice == "SpectralMLP" else pca_hsn
            with st.spinner(f"Running {model_choice} inference..."):
                pred_map, elapsed_ms = run_inference(model, model_choice, input_data, labels)
                metrics = compute_metrics(pred_map, labels)
                st.session_state.results[model_choice] = {
                    "pred_map": pred_map,
                    "elapsed_ms": elapsed_ms,
                    "metrics": metrics,
                }

    has_results = model_choice in st.session_state.results

    # ─────────────────────────────────────────
    # ROW 1 — Images
    # ─────────────────────────────────────────
    st.markdown('<div class="section-header">Segmentation Maps</div>', unsafe_allow_html=True)

    img_col1, img_col2 = st.columns(2)

    with img_col1:
        st.markdown('<div class="plot-container">', unsafe_allow_html=True)
        fig_gt = plot_label_map(labels, "Ground Truth Label Map")
        st.pyplot(fig_gt, use_container_width=True)
        plt.close(fig_gt)
        st.markdown('</div>', unsafe_allow_html=True)

    with img_col2:
        st.markdown('<div class="plot-container">', unsafe_allow_html=True)
        if has_results:
            pred_map = st.session_state.results[model_choice]["pred_map"]
            pred_masked = pred_map * (labels != 0)
            fig_pred = plot_label_map(pred_masked, f"{model_choice} — Prediction (Masked)")
        else:
            # Placeholder
            fig_pred, ax = plt.subplots(figsize=(5, 4))
            fig_pred.patch.set_facecolor('#111827')
            ax.set_facecolor('#0a0e1a')
            ax.text(0.5, 0.5, "Run inference\nto see prediction",
                    ha='center', va='center', color='#3d5a80',
                    fontsize=14, fontfamily='monospace', transform=ax.transAxes)
            ax.axis('off')

        st.pyplot(fig_pred, use_container_width=True)
        plt.close(fig_pred)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # ROW 2 — Metric Cards
    # ─────────────────────────────────────────
    st.markdown('<div class="section-header">Performance Metrics</div>', unsafe_allow_html=True)

    mc1, mc2, mc3, mc4 = st.columns(4)

    color_cls = "" if model_choice == "SpectralMLP" else "orange"

    if has_results:
        m = st.session_state.results[model_choice]["metrics"]
        t = st.session_state.results[model_choice]["elapsed_ms"]

        oa_val     = f"{m['oa']*100:.1f}%"
        recall_val = f"{m['recall']*100:.1f}%"
        f1_val     = f"{m['f1']*100:.1f}%"
        lat_val    = f"{t:.0f}ms"
        lat_sub    = f"{1000/t:.2f} FPS"
    else:
        oa_val = recall_val = f1_val = lat_val = "—"
        lat_sub = "run inference"

    with mc1:
        st.markdown(f"""
        <div class="metric-card {color_cls}">
            <div class="metric-label">Overall Accuracy</div>
            <div class="metric-value {color_cls}">{oa_val}</div>
            <div class="metric-sub">labeled pixels</div>
        </div>""", unsafe_allow_html=True)

    with mc2:
        st.markdown(f"""
        <div class="metric-card {color_cls}">
            <div class="metric-label">Macro Recall</div>
            <div class="metric-value {color_cls}">{recall_val}</div>
            <div class="metric-sub">minority sensitivity</div>
        </div>""", unsafe_allow_html=True)

    with mc3:
        st.markdown(f"""
        <div class="metric-card {color_cls}">
            <div class="metric-label">Macro F1</div>
            <div class="metric-value {color_cls}">{f1_val}</div>
            <div class="metric-sub">precision × recall</div>
        </div>""", unsafe_allow_html=True)

    with mc4:
        st.markdown(f"""
        <div class="metric-card {color_cls}">
            <div class="metric-label">Inference Latency</div>
            <div class="metric-value {color_cls}">{lat_val}</div>
            <div class="metric-sub">{lat_sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # ROW 3 — Per-class charts
    # ─────────────────────────────────────────
    if has_results:
        st.markdown('<div class="section-header">Per-Class Analysis</div>', unsafe_allow_html=True)

        chart_col1, chart_col2 = st.columns(2)
        m = st.session_state.results[model_choice]["metrics"]
        bar_color = "#00d4ff" if model_choice == "SpectralMLP" else "#ff8c00"

        with chart_col1:
            fig_recall = plot_bar_chart(
                m["per_class_recall"],
                f"{model_choice} — Per-Class Recall",
                bar_color, ylabel="Recall"
            )
            st.pyplot(fig_recall, use_container_width=True)
            plt.close(fig_recall)

        with chart_col2:
            fig_acc = plot_bar_chart(
                m["per_class_acc"],
                f"{model_choice} — Per-Class Accuracy",
                bar_color, ylabel="Accuracy"
            )
            st.pyplot(fig_acc, use_container_width=True)
            plt.close(fig_acc)

        # ── Side-by-side comparison if both models run ──
        both_run = "SpectralMLP" in st.session_state.results and \
                   "HybridSN" in st.session_state.results

        if both_run:
            st.markdown("---")
            st.markdown('<div class="section-header">Head-to-Head Comparison</div>', unsafe_allow_html=True)

            mlp_m = st.session_state.results["SpectralMLP"]["metrics"]
            hsn_m = st.session_state.results["HybridSN"]["metrics"]
            mlp_t = st.session_state.results["SpectralMLP"]["elapsed_ms"]
            hsn_t = st.session_state.results["HybridSN"]["elapsed_ms"]

            # Winner determination
            mlp_wins_acc    = mlp_m['oa'] > hsn_m['oa']
            mlp_wins_recall = mlp_m['recall'] > hsn_m['recall']
            mlp_wins_lat    = mlp_t < hsn_t

            def winner(mlp_wins):
                return '<span class="winner-tag">WINNER</span>' if mlp_wins else ''
            def winner_hsn(mlp_wins):
                return '<span class="winner-tag">WINNER</span>' if not mlp_wins else ''

            st.markdown(f"""
            <table style="width:100%; border-collapse:collapse; font-family:'JetBrains Mono',monospace; font-size:0.85rem;">
            <thead>
                <tr style="border-bottom:1px solid #1e3a5f;">
                    <th style="text-align:left; padding:10px; color:#3d5a80; font-size:0.7rem; text-transform:uppercase; letter-spacing:0.1em;">Metric</th>
                    <th style="text-align:center; padding:10px; color:#00d4ff;">SpectralMLP {winner(mlp_wins_acc) if 'acc' in 'acc' else ''}</th>
                    <th style="text-align:center; padding:10px; color:#ff8c00;">HybridSN</th>
                </tr>
            </thead>
            <tbody>
                <tr style="border-bottom:1px solid #111827;">
                    <td style="padding:10px; color:#6b7a99;">Overall Accuracy</td>
                    <td style="text-align:center; padding:10px; color:#00d4ff;">{mlp_m['oa']*100:.1f}% {winner(mlp_wins_acc)}</td>
                    <td style="text-align:center; padding:10px; color:#ff8c00;">{hsn_m['oa']*100:.1f}% {winner_hsn(mlp_wins_acc)}</td>
                </tr>
                <tr style="border-bottom:1px solid #111827;">
                    <td style="padding:10px; color:#6b7a99;">Macro Recall</td>
                    <td style="text-align:center; padding:10px; color:#00d4ff;">{mlp_m['recall']*100:.1f}% {winner(mlp_wins_recall)}</td>
                    <td style="text-align:center; padding:10px; color:#ff8c00;">{hsn_m['recall']*100:.1f}% {winner_hsn(mlp_wins_recall)}</td>
                </tr>
                <tr style="border-bottom:1px solid #111827;">
                    <td style="padding:10px; color:#6b7a99;">Macro F1</td>
                    <td style="text-align:center; padding:10px; color:#00d4ff;">{mlp_m['f1']*100:.1f}%</td>
                    <td style="text-align:center; padding:10px; color:#ff8c00;">{hsn_m['f1']*100:.1f}%</td>
                </tr>
                <tr>
                    <td style="padding:10px; color:#6b7a99;">Inference Latency</td>
                    <td style="text-align:center; padding:10px; color:#00d4ff;">{mlp_t:.0f} ms {winner(mlp_wins_lat)}</td>
                    <td style="text-align:center; padding:10px; color:#ff8c00;">{hsn_t:.0f} ms {winner_hsn(mlp_wins_lat)}</td>
                </tr>
            </tbody>
            </table>
            """, unsafe_allow_html=True)

    # ─────────────────────────────────────────
    # LEGEND
    # ─────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Class Legend</div>', unsafe_allow_html=True)

    legend_cols = st.columns(4)
    for i, c in enumerate(range(1, NUM_CLASSES + 1)):
        col = legend_cols[i % 4]
        r, g, b = (SPY_COLORS[c] * 255).astype(int)
        col.markdown(
            f'<div style="display:flex; align-items:center; gap:8px; margin:4px 0;">'
            f'<div style="width:14px; height:14px; border-radius:3px; background:rgb({r},{g},{b}); flex-shrink:0;"></div>'
            f'<span style="font-size:0.75rem; color:#6b7a99; font-family:monospace;">{c}: {INDIAN_PINES_CLASSES[c]}</span>'
            f'</div>',
            unsafe_allow_html=True
        )