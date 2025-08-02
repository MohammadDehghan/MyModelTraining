import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.nn import BCEWithLogitsLoss
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from config import CFG, LABEL_COLS
from model import MultiBackboneModel
from data import process_dicom_series
from transforms import get_inference_transform

class RSNADataset(Dataset):
    def __init__(self, df, dicom_root, transform=None):
        self.df = df.reset_index(drop=True)
        self.dicom_root = dicom_root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        series_id = row['SeriesInstanceUID']
        label = row[LABEL_COLS].values.astype(np.float32)
        series_path = os.path.join(self.dicom_root, series_id)
        volume, metadata = process_dicom_series(series_path)
        middle_slice = volume[CFG.num_slices // 2]
        mip = np.max(volume, axis=0)
        std_proj = np.std(volume, axis=0).astype(np.float32)
        if std_proj.max() > std_proj.min():
            std_proj = ((std_proj - std_proj.min()) / (std_proj.max() - std_proj.min()) * 255).astype(np.uint8)
        else:
            std_proj = np.zeros_like(std_proj, dtype=np.uint8)
        image = np.stack([middle_slice, mip, std_proj], axis=-1)
        if self.transform:
            image = self.transform(image=image)['image']
        age_normalized = metadata['age'] / 100.0
        sex = metadata['sex']
        meta_tensor = torch.tensor([age_normalized, sex], dtype=torch.float32)
        return image, meta_tensor, torch.tensor(label, dtype=torch.float32)

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    for images, metas, targets in tqdm(loader, desc='Train', leave=False):
        images = images.to(device)
        metas = metas.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(images, metas)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)

def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_outputs = []
    all_targets = []
    with torch.no_grad():
        for images, metas, targets in tqdm(loader, desc='Valid', leave=False):
            images = images.to(device)
            metas = metas.to(device)
            targets = targets.to(device)
            outputs = model(images, metas)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * images.size(0)
            all_outputs.append(torch.sigmoid(outputs).cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    avg_loss = running_loss / len(loader.dataset)
    return avg_loss, np.concatenate(all_outputs), np.concatenate(all_targets)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True, help='Path to train CSV with SeriesInstanceUID and labels')
    parser.add_argument('--dicom_root', type=str, required=True, help='Root directory containing DICOM series folders')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--out', type=str, default='model_best.pth')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv(args.csv)
    train_df, val_df = train_test_split(df, test_size=args.val_split, random_state=42)
    transform = get_inference_transform()
    train_ds = RSNADataset(train_df, args.dicom_root, transform=transform)
    val_ds = RSNADataset(val_df, args.dicom_root, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)
    model = MultiBackboneModel(CFG.model_selection, num_classes=len(LABEL_COLS), pretrained=True).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = BCEWithLogitsLoss()
    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        print(f'Epoch {epoch+1}/{args.epochs}')
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_outputs, val_targets = validate_one_epoch(model, val_loader, criterion, device)
        print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'best_score': -val_loss,
                'model_config': {},
                'training_config': {
                    'image_size': CFG.image_size,
                    'num_classes': len(LABEL_COLS)
                }
            }, args.out)
            print(f'Best model saved to {args.out}')

if __name__ == '__main__':
    main() 