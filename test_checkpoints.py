
from pathlib import Path
from model.class_model import ClassificationModel
from model.pretrain_model import ConsistencyPretrainEncoderModel

root = Path(__file__).resolve().parent
checkpoint_dir = root / "checkpoints"

sync_path = next(checkpoint_dir.glob("consistency_model_*.ckpt"))
class_path = next(checkpoint_dir.glob("class_model_*.ckpt"))

print("Loading synchronization model...")

sync_model = ConsistencyPretrainEncoderModel.load_from_checkpoint(
    str(sync_path),
    map_location="cpu",
    max_len=500
)
sync_model.eval()

print("Synchronization model loaded!")

print("Loading classification model...")

class_model = ClassificationModel.load_from_checkpoint(
    str(class_path),
    map_location="cpu"
)
class_model.eval()

print("Classification model loaded!")
print("Both checkpoints loaded successfully!")
