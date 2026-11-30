from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- data: SentNoB (noisy Bangla social-media comments; 0 neutral, 1 positive, 2 negative) ---
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])   # Train.csv / Val.csv / Test.csv anywhere here
    hf_repo: str = "khondoker/SentNoB"
    labels: tuple = ("neutral", "positive", "negative")
    max_len: int = 128
    normalize: bool = True                  # csebuetnlp normalizer (as in BanglaBERT pre-training) if installed

    # --- teacher: BanglaBERT (ELECTRA-base, 110 M) fine-tuned ---
    teacher_model: str = "csebuetnlp/banglabert"
    teacher_epochs: int = 4
    teacher_lr: float = 2e-5

    # --- students (knowledge distillation from the teacher's logits) ---
    small_model: str = "csebuetnlp/banglabert_small"     # ELECTRA-small, 13 M
    student_layers: tuple = (0, 2, 4, 6, 8, 10)           # 6-layer student initialised from these teacher layers
    student_epochs: int = 6
    student_lr: float = 5e-5
    small_lr: float = 1e-4
    kd_alpha: float = 0.5                    # weight of the KD loss (1 - alpha on the hard labels)
    kd_temperature: float = 2.0
    small_without_kd: bool = True            # also train BanglaBERT-small on labels only (shows what KD adds)

    batch_size: int = 32
    warmup_ratio: float = 0.1
    ckpt_every: int = 200                    # optimizer steps between bucket checkpoints
    stop_after_steps: int = 0                # >0: pause after this many steps in this session (resume later)

    # --- export + benchmark ---
    opset: int = 17
    bench_seq: tuple = (64, 128)
    bench_threads: tuple = (1, 4)            # 1 thread ~ one mobile big core
    bench_runs: int = 100
    eval_batch: int = 64

    # --- outputs ---
    work_dir: str = "/kaggle/working/compress"
    hub_model_repo: str = ""                 # e.g. "your-hf-user/banglabert-sentiment-mobile" (needs HF_TOKEN)
    hub_space_repo: str = ""                 # e.g. "your-hf-user/banglabert-mobile-demo"     (Streamlit Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints in your GCS bucket -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "banglabert-mobile"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
