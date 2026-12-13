"""Télécharge uniquement les catégories texture MVTec AD (grid, tile) depuis le miroir HF.
Licence MVTec AD : CC BY-NC-SA 4.0 - ne pas redistribuer les images."""
import csv, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
BASE = "https://huggingface.co/datasets/TheoM55/mvtec_anomaly_detection/resolve/main/"
CATS = sys.argv[1:] or ["grid", "tile"]
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "mvtec"); os.makedirs(root, exist_ok=True)
jobs = []
for r in csv.DictReader(open(os.path.join(root, "..", "mvtec_metadata.csv"))):
    if r["object"] in CATS:
        jobs.append(("images/" + r["path"], r["path"]))
        if r["mask_path"]:
            jobs.append(("masks/" + r["mask_path"], r["mask_path"]))
def get(j):
    src, dst = j; dst = os.path.join(root, dst)
    if os.path.exists(dst): return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    urllib.request.urlretrieve(BASE + src, dst + ".part"); os.replace(dst + ".part", dst)
with ThreadPoolExecutor(16) as ex: list(ex.map(get, jobs))
print("ok", len(jobs), "fichiers")
