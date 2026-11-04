
from pathlib import Path
import csv
import json

import torch

from dataset.fakeavceleb_inference import FakeAVCelebPretrain
from model.class_model import ClassificationModel
from model.pretrain_model import ConsistencyPretrainEncoderModel


# Project paths
ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "experiments" / "samples"
CHECKPOINT_DIR = ROOT / "checkpoints"

SYNC_PATH = next(CHECKPOINT_DIR.glob("consistency_model_*.ckpt"))
CLASS_PATH = next(CHECKPOINT_DIR.glob("class_model_*.ckpt"))

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# Prepare metadata for the sample dataset
metadata_dir = DATASET_ROOT / "FakeAVCeleb"
metadata_dir.mkdir(parents=True, exist_ok=True)

entries = []

for label in ("real", "fake"):
    for video_path in sorted((DATASET_ROOT / label).glob("*.mp4")):
        entries.append({
            "source": "sample",
            "target1": "-",
            "target2": "-",
            "method": "real" if label == "real" else "unknown",
            "category": "sample",
            "type": "RealVideo-RealAudio" if label == "real" else "unknown",
            "race": "unknown",
            "gender": "unknown",
            "filename": video_path.name,
            "path": label,
            "feature_file": video_path.stem + ".pkl"
        })

(metadata_dir / "meta_data.json").write_text(
    json.dumps(entries, indent=2)
)
(metadata_dir / "voxceleb_data.json").write_text("[]")

print(f"Found {len(entries)} videos")


# Load models
print("Loading synchronization model...")

sync_model = ConsistencyPretrainEncoderModel.load_from_checkpoint(
    str(SYNC_PATH),
    map_location="cpu",
    max_len=500
).to(device).eval()

print("Loading classification model...")

class_model = ClassificationModel.load_from_checkpoint(
    str(CLASS_PATH),
    map_location="cpu"
).to(device).eval()


# Prepare dataset
dataset = FakeAVCelebPretrain(
    subset="test",
    root=str(DATASET_ROOT),
    frame_padding=500
)

#print("\nDataset sample mapping:")

# for i in range(len(dataset)):
#     item = dataset[i]

#     print(
#         f"Index {i}: "
#         f"filePath={item.get('filePath', 'MISSING')}, "
#         f"frames={item['video_frames']}"
#     )

results = []


# Run inference
for i in range(len(dataset)):
    sample = dataset[i]

    video = sample["video"].unsqueeze(0).to(device)
    audio = sample["audio"].unsqueeze(0).to(device)

    num_frames = int(sample["video_frames"])

    padding_mask = (
        torch.arange(video.shape[2], device=device)
        .unsqueeze(0) >= num_frames
    )

    with torch.inference_mode():
        outputs = sync_model(video, audio, padding_mask)

        logits = class_model(
            outputs[3],
            outputs[6],
            outputs[7],
            torch.tensor([num_frames], device=device),
            padding_mask
        )

        prob_real = torch.sigmoid(logits).item()

    filename = Path(sample["filePath"]).name
    actual = Path(sample["filePath"]).parent.name.upper()
    predicted = "REAL" if prob_real >= 0.5 else "FAKE"

    print(
        f"{filename}: actual={actual}, "
        f"predicted={predicted}, "
        f"P(real)={prob_real:.6f}",
        flush=True
    )

    results.append({
        "filename": filename,
        "actual": actual,
        "predicted": predicted,
        "prob_real": prob_real
    })


# Save results
output_path = ROOT / "experiments" / "local_results.csv"

with open(output_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("Results saved to:", output_path)
