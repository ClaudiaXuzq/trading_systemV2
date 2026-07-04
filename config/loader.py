import yaml
from pathlib import Path

BASE_DIR = Path(__file__).parent

def load_config(symbol: str) -> dict:
    with open(BASE_DIR / "base.yaml") as f:
        config = yaml.safe_load(f)

    coin_path = BASE_DIR / f"{symbol.lower()}.yaml"
    if coin_path.exists():
        with open(coin_path) as f:
            overrides = yaml.safe_load(f) or {}
        config.update(overrides)

    config["symbol"] = symbol.upper()
    config["data_path"]   = f"data/raw/{symbol.lower()}_30m.csv"
    config["trades_path"] = f"outputs/{symbol.lower()}/trades_baseline_{symbol.lower()}.csv"
    config["model_dir"]   = f"lstm/models/{symbol.lower()}/"
    config["output_dir"]  = f"outputs/{symbol.lower()}/"

    return config