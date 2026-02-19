from dataclasses import dataclass
from pathlib import Path


MALIGNANT_CLASSES = {"mel", "bcc", "akiec"}
BENIGN_CLASSES = {"nv", "bkl", "df", "vasc"}
ALL_CLASSES = MALIGNANT_CLASSES | BENIGN_CLASSES

CLASS_TO_BINARY = {name: int(name in MALIGNANT_CLASSES) for name in ALL_CLASSES}


@dataclass(frozen=True)
class TrainingConfig:
    image_size: int = 256
    batch_size: int = 32
    stage1_epochs: int = 15
    stage2_epochs: int = 30
    stage1_lr: float = 1e-3
    stage2_lr: float = 5e-5
    stage1_warmup_epochs: int = 3
    stage1_warmup_start_lr: float = 1e-5
    dropout_rate: float = 0.4
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    unfreeze_top_fraction: float = 0.5
    cosine_decay_alpha: float = 0.1
    early_stopping_patience: int = 8
    use_metadata: bool = True
    mixup_alpha: float = 0.2
    mixup_probability: float = 0.35
    cutmix_alpha: float = 1.0
    cutmix_probability: float = 0.35
    random_seed: int = 42
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1

    data_root: Path = Path("data")
    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    logs_dir: Path = Path("logs")

    metadata_candidates: tuple[str, ...] = (
        "HAM10000_metadata.csv",
        "metadata.csv",
    )


def ensure_project_dirs(cfg: TrainingConfig) -> None:
    """Create common project directories if missing."""
    for path in (
        cfg.raw_data_dir,
        cfg.processed_data_dir,
        cfg.models_dir,
        cfg.logs_dir,
        Path("notebooks"),
    ):
        path.mkdir(parents=True, exist_ok=True)
