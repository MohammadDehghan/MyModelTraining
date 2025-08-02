import os
import gc
import shutil
import torch
import numpy as np
import polars as pl
from torch.cuda.amp import autocast
from config import CFG, MODEL_PATHS, ID_COL, LABEL_COLS
from model import MultiBackboneModel
from data import process_dicom_series
from transforms import get_inference_transform, get_tta_transforms

global MODELS, TRANSFORM, TTA_TRANSFORMS
MODELS = {}
TRANSFORM = None
TTA_TRANSFORMS = None

def load_single_model(model_name: str, model_path: str) -> torch.nn.Module:
    print(f"Loading {model_name} from {model_path}...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    checkpoint = torch.load(model_path, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), weights_only=False)
    model_config = checkpoint.get('model_config', {})
    training_config = checkpoint.get('training_config', {})
    if 'image_size' in training_config:
        CFG.image_size = training_config['image_size']
    model = MultiBackboneModel(
        model_name=model_name,
        num_classes=training_config.get('num_classes', 14),
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.0
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    model.eval()
    print(f"Loaded {model_name} with best score: {checkpoint.get('best_score', 'N/A'):.4f}")
    return model

def load_models():
    global MODELS, TRANSFORM, TTA_TRANSFORMS
    print("Loading models...")
    if CFG.use_ensemble:
        for model_name, model_path in MODEL_PATHS.items():
            try:
                MODELS[model_name] = load_single_model(model_name, model_path)
            except Exception as e:
                print(f"Warning: Could not load {model_name}: {e}")
    else:
        if CFG.model_selection in MODEL_PATHS:
            model_path = MODEL_PATHS[CFG.model_selection]
            MODELS[CFG.model_selection] = load_single_model(CFG.model_selection, model_path)
        else:
            raise ValueError(f"Unknown model: {CFG.model_selection}")
    TRANSFORM = get_inference_transform()
    if CFG.use_tta:
        TTA_TRANSFORMS = get_tta_transforms()
    print(f"Models loaded: {list(MODELS.keys())}")
    print("Warming up models...")
    dummy_image = torch.randn(1, 3, CFG.image_size, CFG.image_size).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    dummy_meta = torch.randn(1, 2).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    with torch.no_grad():
        for model in MODELS.values():
            _ = model(dummy_image, dummy_meta)
    print("Ready for inference!")

def predict_single_model(model: torch.nn.Module, image: np.ndarray, meta_tensor: torch.Tensor) -> np.ndarray:
    predictions = []
    if CFG.use_tta and TTA_TRANSFORMS:
        for transform in TTA_TRANSFORMS[:CFG.tta_transforms]:
            aug_image = transform(image=image)['image']
            aug_image = aug_image.unsqueeze(0).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
            with torch.no_grad():
                with autocast(enabled=CFG.use_amp):
                    output = model(aug_image, meta_tensor)
                    pred = torch.sigmoid(output)
                    predictions.append(pred.cpu().numpy())
        return np.mean(predictions, axis=0).squeeze()
    else:
        image_tensor = TRANSFORM(image=image)['image']
        image_tensor = image_tensor.unsqueeze(0).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        with torch.no_grad():
            with autocast(enabled=CFG.use_amp):
                output = model(image_tensor, meta_tensor)
                return torch.sigmoid(output).cpu().numpy().squeeze()

def predict_ensemble(image: np.ndarray, meta_tensor: torch.Tensor) -> np.ndarray:
    all_predictions = []
    weights = []
    for model_name, model in MODELS.items():
        pred = predict_single_model(model, image, meta_tensor)
        all_predictions.append(pred)
        weights.append(CFG.ensemble_weights.get(model_name, 1.0))
    weights = np.array(weights) / np.sum(weights)
    predictions = np.array(all_predictions)
    return np.average(predictions, weights=weights, axis=0)

def _predict_inner(series_path: str) -> pl.DataFrame:
    global MODELS
    if not MODELS:
        load_models()
    series_id = os.path.basename(series_path)
    volume, metadata = process_dicom_series(series_path)
    middle_slice = volume[CFG.num_slices // 2]
    mip = np.max(volume, axis=0)
    std_proj = np.std(volume, axis=0).astype(np.float32)
    if std_proj.max() > std_proj.min():
        std_proj = ((std_proj - std_proj.min()) / (std_proj.max() - std_proj.min()) * 255).astype(np.uint8)
    else:
        std_proj = np.zeros_like(std_proj, dtype=np.uint8)
    image = np.stack([middle_slice, mip, std_proj], axis=-1)
    age_normalized = metadata['age'] / 100.0
    sex = metadata['sex']
    meta_tensor = torch.tensor([[age_normalized, sex]], dtype=torch.float32).to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    if CFG.use_ensemble:
        final_pred = predict_ensemble(image, meta_tensor)
    else:
        model = MODELS[CFG.model_selection]
        final_pred = predict_single_model(model, image, meta_tensor)
    predictions_df = pl.DataFrame(
        data=[[series_id] + final_pred.tolist()],
        schema=[ID_COL] + LABEL_COLS,
        orient='row'
    )
    return predictions_df.drop(ID_COL)

def predict_fallback(series_path: str) -> pl.DataFrame:
    series_id = os.path.basename(series_path)
    predictions = pl.DataFrame(
        data=[[series_id] + [0.1] * len(LABEL_COLS)],
        schema=[ID_COL] + LABEL_COLS,
        orient='row'
    )
    shutil.rmtree('/kaggle/shared', ignore_errors=True)
    return predictions.drop(ID_COL)

def predict(series_path: str) -> pl.DataFrame:
    try:
        return _predict_inner(series_path)
    except Exception as e:
        print(f"Error during prediction for {os.path.basename(series_path)}: {e}")
        print("Using fallback predictions.")
        predictions = pl.DataFrame(
            data=[[0.1] * len(LABEL_COLS)],
            schema=LABEL_COLS,
            orient='row'
        )
        return predictions
    finally:
        shared_dir = '/kaggle/shared'
        shutil.rmtree(shared_dir, ignore_errors=True)
        os.makedirs(shared_dir, exist_ok=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect() 