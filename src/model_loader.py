from pathlib import Path
import joblib
import gdown
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

FILES = {
    "random_forest.pkl": "1WqPcP93KDoujjKtUuG-A2URpAocayGAz",
    "preprocessor.pkl": "1hJQ8HQ0q2B-kx3YP2E19LKtwGEQH1VWS",
    "label_encoder.pkl": "14bDWABxm-hc37i28ZWPv-XicjOJbzp0Q"
}


def get_artifact(filename):

    path = MODEL_DIR / filename

    if not path.exists():

        print(f"Downloading {filename}...")

        gdown.download(
            url=f"https://drive.google.com/uc?id={FILES[filename]}",
            output=str(path),
            quiet=False
        )

    return joblib.load(path)




@st.cache_resource
def load_models():
    model = get_artifact("random_forest.pkl")
    preprocessor = get_artifact("preprocessor.pkl")
    label_encoder = get_artifact("label_encoder.pkl")
    return model, preprocessor,label_encoder