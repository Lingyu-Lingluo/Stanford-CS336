import os
import urllib.request
import gzip
import shutil
from tqdm import tqdm

HF_MIRROR = "https://hf-mirror.com"
#HF_MIRROR = "https://huggingface.co"

URLS = {
    "owt_train.txt.gz": f"{HF_MIRROR}/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz",
    "owt_valid.txt.gz": f"{HF_MIRROR}/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz",
}

OUTPUT_DIR = "resources/OpenWebText"

def download_file(url, dest):
    print(f"Downloading {url} ...")
    response = urllib.request.urlopen(url)
    total = int(response.headers.get('Content-Length', 0))
    with open(dest, 'wb') as f, tqdm(total=total, unit='B', unit_scale=True, desc=os.path.basename(dest)) as pbar:
        while True:
            chunk = response.read(8192)
            if not chunk:
                break
            f.write(chunk)
            pbar.update(len(chunk))
    print(f"  -> Saved to {dest}")

def decompress_gz(gz_path, out_path):
    print(f"Decompressing {gz_path} ...")
    with gzip.open(gz_path, 'rb') as f_in, open(out_path, 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)
    os.remove(gz_path)
    print(f"  -> {out_path}")

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for filename, url in URLS.items():
        gz_path = os.path.join(OUTPUT_DIR, filename)
        txt_path = gz_path.replace(".gz", "")
        if os.path.exists(txt_path):
            print(f"{txt_path} already exists, skipping.")
            continue
        download_file(url, gz_path)
        decompress_gz(gz_path, txt_path)
    print("Done! Files are in", OUTPUT_DIR)
