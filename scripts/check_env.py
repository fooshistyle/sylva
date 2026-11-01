"""Vérifie que l'environnement du projet est prêt."""
import importlib
import platform
import sys

PACKAGES = [
    "tensorflow", "numpy", "pandas", "sklearn", "skimage", "PIL",
    "matplotlib", "seaborn", "codecarbon", "shap", "fastapi", "streamlit",
]

print(f"Python {sys.version.split()[0]} sur {platform.system()} {platform.machine()}")
ok = True
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"  OK   {name} {getattr(mod, '__version__', '')}")
    except ImportError:
        ok = False
        print(f"  KO   {name} non installé")

try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPU visibles par TensorFlow : {len(gpus)} (normal : 0 en local, l'entraînement se fait sur Kaggle/Colab)")
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"TensorFlow ne se charge pas : {e}")

print("\nEnvironnement prêt." if ok else "\nIl manque des paquets : relance pip install -r requirements.txt")
