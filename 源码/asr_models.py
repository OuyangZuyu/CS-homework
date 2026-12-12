from project_paths import DATA_DIR

MODEL_CHOICES = ("tiny.en", "base.en", "small.en", "medium.en", "large-v3")
DEFAULT_MODEL = "small.en"


def model_source(name: str) -> str:
    local = DATA_DIR / "models" / name
    if all((local / file).is_file() for file in ("model.bin", "config.json", "tokenizer.json")):
        return str(local)
    return name


def add_model_arguments(parser):
    parser.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL)
    parser.add_argument("--asr-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-type", choices=("int8", "float16", "int8_float16", "float32"))


def compute_type_for(device: str, compute: str | None) -> str:
    return compute or ("float16" if device == "cuda" else "int8")
