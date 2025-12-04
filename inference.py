import os
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
from model import AutoformerClassifier
from tqdm import tqdm
import matplotlib.pyplot as plt

# 📌 配置
INPUT_TIF = 'D:\DeepL\composite\Composite_Image.tif'
OUTPUT_TIF = 'classified1.tif'
COLOR_TIF = 'classified_rgb1.tif'
MODEL_PATH = 'saved_models/best_model.pth'

INPUT_DIM = 4         # 每个时间步特征维度
TIME_STEPS = 6        # 时间步
D_MODEL = 64
NUM_CLASSES = 4

BLOCK_SIZE = 512
BATCH_SIZE = 1024

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'✅ Using device: {device}')

# 🎨 分类颜色映射 (自己根据实际改)
color_map = {
    0: (0, 0, 0),         # 背景
    1: (0, 255, 0),       # 类别1
    2: (0, 0, 255),       # 类别2
    3: (255, 0, 0),       # 类别3
}

def get_rgb(pred_map):
    h, w = pred_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in color_map.items():
        mask = pred_map == cls
        rgb[mask] = color
    return np.transpose(rgb, (2, 0, 1))  # (3, H, W)

# 📌 加载模型
model = AutoformerClassifier(INPUT_DIM, D_MODEL, NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

with rasterio.open(INPUT_TIF) as src:
    profile = src.profile
    W, H = src.width, src.height
    bands = src.count

    expected_bands = INPUT_DIM * TIME_STEPS
    assert bands == expected_bands, f"❌ 输入影像波段数({bands}) != {expected_bands}"

    profile_class = profile.copy()
    profile_class.update(dtype=rasterio.uint8, count=1)

    profile_rgb = profile.copy()
    profile_rgb.update(dtype=rasterio.uint8, count=3)

    with rasterio.open(OUTPUT_TIF, 'w', **profile_class) as dst_class, \
         rasterio.open(COLOR_TIF, 'w', **profile_rgb) as dst_rgb:

        tiles = []
        for i in range(0, H, BLOCK_SIZE):
            for j in range(0, W, BLOCK_SIZE):
                win_w = min(BLOCK_SIZE, W - j)
                win_h = min(BLOCK_SIZE, H - i)
                tiles.append((i, j, win_h, win_w))

        pbar = tqdm(tiles, desc="🖥️ 推理中", unit='tile')

        for i, j, win_h, win_w in pbar:
            window = Window(j, i, win_w, win_h)
            block = src.read(window=window)  # (bands, h, w)

            block = np.transpose(block, (1, 2, 0))  # (h, w, bands)
            block_reshaped = block.reshape(win_h, win_w, TIME_STEPS, INPUT_DIM)
            samples = block_reshaped.reshape(-1, TIME_STEPS, INPUT_DIM)

            samples = torch.from_numpy(samples).float().to(device)
            X_mark = torch.zeros(samples.shape[0], TIME_STEPS, 4, dtype=torch.long).to(device)

            preds = []
            with torch.no_grad():
                for k in range(0, samples.shape[0], BATCH_SIZE):
                    batch_X = samples[k:k+BATCH_SIZE]
                    batch_Xm = X_mark[k:k+BATCH_SIZE]
                    logits = model(batch_X, batch_Xm)
                    pred = logits.argmax(dim=1).cpu().numpy()
                    preds.append(pred)

            preds = np.concatenate(preds)
            pred_map = preds.reshape(win_h, win_w).astype(np.uint8)

            dst_class.write(pred_map, 1, window=window)

            rgb_map = get_rgb(pred_map)
            dst_rgb.write(rgb_map, window=window)

print(f"✅ 推理完成！结果保存为：\n  ➡️ 分类影像: {OUTPUT_TIF}\n  ➡️ 彩色影像: {COLOR_TIF}")
