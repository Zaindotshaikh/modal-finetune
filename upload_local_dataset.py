"""
Upload your local train.jsonl to Modal Volume for testing
"""
import modal

app = modal.App("upload-local-dataset")

# Connect to Modal Volume
volume = modal.Volume.from_name("finetune-datasets", create_if_missing=True)


@app.function(
    image=modal.Image.debian_slim(),
    volumes={"/datasets": volume},
    timeout=300,
)
def upload_file(file_content: bytes, dataset_name: str):
    """Upload file content to Modal Volume"""
    # Write to volume
    volume_path = f"/datasets/{dataset_name}.jsonl"
    with open(volume_path, "wb") as f:
        f.write(file_content)
    
    file_size_mb = len(file_content) / (1024 * 1024)
    print(f"✅ Uploaded {dataset_name}: {file_size_mb:.2f} MB")
    
    # Commit volume
    volume.commit()
    
    return {"name": dataset_name, "size_mb": file_size_mb}


@app.local_entrypoint()
def main():
    """Upload train.jsonl to Modal Volume"""
    import os
    
    train_file = "train.jsonl"
    
    if not os.path.exists(train_file):
        print(f"❌ Error: {train_file} not found!")
        print(f"   Current directory: {os.getcwd()}")
        return
    
    print(f"📤 Uploading {train_file} to Modal Volume...")
    
    # Read file content
    with open(train_file, "rb") as f:
        file_content = f.read()
    
    # Upload
    result = upload_file.remote(file_content, "train")
    
    print(f"\n✅ Dataset uploaded successfully!")
    print(f"   Dataset name: train")
    print(f"   Size: {result['size_mb']:.2f} MB")
    print(f"\n💡 Use 'train' as dataset_name in your fine-tuning jobs")

