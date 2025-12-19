"""
Script to upload datasets to Modal Volume
Run this once to populate the datasets volume
"""
import modal
import requests
from pathlib import Path

app = modal.App("upload-datasets")

# Connect to Modal Volume
volume = modal.Volume.from_name("finetune-datasets", create_if_missing=True)

# High-quality datasets for fine-tuning
DATASETS = {
    "alpaca-cleaned": {
        "url": "https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/main/data/train-00000-of-00001.parquet",
        "format": "parquet",
    },
    "openhermes-2.5": {
        "url": "https://huggingface.co/datasets/teknium/OpenHermes-2.5/resolve/main/openhermes2.5.jsonl",
        "format": "jsonl",
    },
    "evol-instruct-70k": {
        "url": "https://huggingface.co/datasets/nvidia/evol-instruct-70k/resolve/main/evol_instruct_70k.jsonl",
        "format": "jsonl",
    },
    # Add more datasets as needed
}


@app.function(
    image=modal.Image.debian_slim().pip_install("requests", "pandas", "pyarrow"),
    volumes={"/datasets": volume},
    timeout=3600,
)
def upload_dataset(name: str, url: str, format: str):
    """Upload a single dataset to Modal Volume"""
    print(f"📥 Downloading {name} from {url}...")
    
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    # Save to volume
    if format == "jsonl":
        filename = f"/datasets/{name}.jsonl"
    elif format == "parquet":
        filename = f"/datasets/{name}.parquet"
    else:
        filename = f"/datasets/{name}"
    
    with open(filename, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    
    file_size_mb = Path(filename).stat().st_size / (1024 * 1024)
    print(f"✅ Uploaded {name}: {file_size_mb:.2f} MB")
    
    # Commit volume
    volume.commit()
    
    return {"name": name, "size_mb": file_size_mb}


@app.local_entrypoint()
def main():
    """Upload all datasets"""
    print("🚀 Starting dataset upload...")
    
    for name, info in DATASETS.items():
        print(f"\n📦 Uploading {name}...")
        result = upload_dataset.remote(name, info["url"], info["format"])
        print(f"   ✅ {result['name']}: {result['size_mb']:.2f} MB")
    
    print("\n✅ All datasets uploaded successfully!")
    print("\nTo use these datasets, reference them by name in your fine-tuning jobs:")
    for name in DATASETS.keys():
        print(f"  - {name}")

