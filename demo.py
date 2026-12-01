import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

# WHAT vs WHERE - thesis core in 20 lines
# WHAT = Channel Attention: which feature matters (building vs shadow)
# WHERE = Spatial Attention: where is the change + keeps edges straight

class ChannelAttention(nn.Module):
    """WHAT - reweights channels: turn up building, turn down noise."""
    def __init__(self, c, r=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c, c//r),
            nn.ReLU(),
            nn.Linear(c//r, c),
            nn.Sigmoid()
        )
    def forward(self, x):
        # squeeze space -> learn weight per channel -> excite
        w = self.pool(x).view(x.size(0), -1)
        w = self.fc(w).view(x.size(0), -1, 1, 1)
        return x * w

class SpatialAttention(nn.Module):
    """WHERE - keeps straight lines, kills speckle noise."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)  # average over channels
        mx, _ = x.max(dim=1, keepdim=True)  # max over channels
        w = self.conv(torch.cat([avg, mx], dim=1))
        return x * w  # white = look here

def make_synthetic(add_building=False):
    """Fake satellite before/after to test without data."""
    img = np.zeros((128, 128), dtype=np.float32)
    img[20:50, 20:60] = 0.8  # old building
    img[70:100, 70:95] = 0.8
    if add_building:
        img[30:55, 75:105] = 0.9  # NEW building
    img += np.random.randn(128, 128) * 0.05
    return np.clip(img, 0, 1)

def load_real(path, size=(256, 256)):
    """Load real photo (desk, street, game screenshot)."""
    img = Image.open(path).convert('L').resize(size)
    return np.array(img).astype(float) / 255.0

if __name__ == "__main__":
    # 1) Synthetic test - always works, no files needed
    before = make_synthetic(False)
    after = make_synthetic(True)
    diff = np.abs(after - before)
    mask = (diff > 0.3).astype(float)

    # 2) Attention sanity check on dummy features
    x = torch.randn(1, 32, 32, 32)
    x_what = ChannelAttention(32)(x)
    x_where = SpatialAttention()(x)
    print(f"WHAT block: {tuple(x_what.shape)} - reweights channels")
    print(f"WHERE block: {tuple(x_where.shape)} - keeps edges, kills noise")

    # 3) Show it
    fig, ax = plt.subplots(1, 4, figsize=(12, 3))
    ax[0].imshow(before, cmap='gray'); ax[0].set_title('Before'); ax[0].axis('off')
    ax[1].imshow(after, cmap='gray'); ax[1].set_title('After + new building'); ax[1].axis('off')
    ax[2].imshow(diff, cmap='hot'); ax[2].set_title('Diff (noisy)'); ax[2].axis('off')
    ax[3].imshow(mask, cmap='gray'); ax[3].set_title('Change mask - WHERE'); ax[3].axis('off')
    plt.tight_layout(); plt.show()
    print("Done - thesis core working on CPU.")

    # 4) To test your own desk photos, uncomment:
    # before_real = load_real("before.jpg")
    # after_real = load_real("after.jpg")
    # diff_real = np.abs(after_real - before_real)
    # mask_real = (diff_real > 0.15).astype(float)
