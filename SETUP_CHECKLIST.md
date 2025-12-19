# Setup Checklist: Production Fine-Tuning Pipeline

## ✅ Required Setup (Must Have)

### 1. Modal Account & Authentication
```bash
# Install Modal
pip install modal

# Authenticate
modal token new

# Verify
modal token show
```
**Status**: ⬜ Not Done / ✅ Done

---

### 2. HuggingFace Token (REQUIRED)
```bash
modal secret create hf-token HF_TOKEN=your_huggingface_token_here
```

**How to get:**
1. Go to https://huggingface.co/settings/tokens
2. Create a new token (read access minimum)
3. Copy the token (starts with `hf_`)

**Status**: ⬜ Not Done / ✅ Done

---

### 3. WandB API Key (REQUIRED for monitoring)
```bash
modal secret create wandb-key WANDB_API_KEY=32aed75b64743e06a5d60e9d3499f4642a41e893
```

**Status**: ✅ Done (already added above)

**Note**: WandB is optional but highly recommended. If you skip it, training will still work but you won't get visual dashboards.

---

### 4. Create Modal Volumes (REQUIRED)
```bash
# Datasets volume (2 TB recommended)
modal volume create finetune-datasets --size 2048

# Checkpoints volume (4 TB recommended)
modal volume create finetune-checkpoints --size 4096

# Verify volumes
modal volume list
```

**Status**: ⬜ Not Done / ✅ Done

---

### 5. Deploy the App (REQUIRED)
```bash
modal deploy modal_finetune_prod/app.py
```

**Status**: ⬜ Not Done / ✅ Done

---

## ⚠️ Optional Setup (Nice to Have)

### 6. AWS S3 (OPTIONAL - for storing final adapters)
**You said you don't need this for now - that's fine!**

If you want to add it later:
```bash
modal secret create aws-creds \
  AWS_ACCESS_KEY_ID=your_access_key \
  AWS_SECRET_ACCESS_KEY=your_secret_key
```

**Status**: ⬜ Skipped (not needed for now)

---

### 7. Upload Datasets (OPTIONAL - if using pre-uploaded datasets)
```bash
modal run modal_finetune_prod/scripts/upload_datasets.py
```

Or upload your own dataset manually.

**Status**: ⬜ Not Done / ✅ Done

---

## 🚀 Quick Start Commands (Copy & Paste)

Run these commands in order:

```bash
# 1. Install Modal (if not already installed)
pip install modal

# 2. Authenticate with Modal
modal token new

# 3. Create HuggingFace secret (REQUIRED)
# Get your token from: https://huggingface.co/settings/tokens
modal secret create hf-token HF_TOKEN=your_token_here

# 4. Create WandB secret (DONE - already added above)
# ✅ Already done!

# 5. Create volumes
modal volume create finetune-datasets --size 2048
modal volume create finetune-checkpoints --size 4096

# 6. Deploy the app
modal deploy modal_finetune_prod/app.py

# 7. Test with a simple job
python modal_finetune_prod/examples/submit_job.py
```

---

## 📋 Minimum Requirements Summary

**To get started, you need:**

1. ✅ **Modal account** - Free tier available
2. ⬜ **HuggingFace token** - Get from https://huggingface.co/settings/tokens
3. ✅ **WandB API key** - Already added!
4. ⬜ **Modal Volumes** - Create 2 volumes (datasets + checkpoints)
5. ⬜ **Deploy app** - Run `modal deploy`

**You DON'T need:**
- ❌ S3 (optional, for storing adapters)
- ❌ AWS account (only if using S3)
- ❌ Pre-uploaded datasets (can upload later)

---

## 🎯 Next Steps After Setup

1. **Upload your dataset** to Modal Volume
2. **Submit your first job** using `submit_job.remote()`
3. **Monitor in WandB** at https://wandb.ai
4. **Check job status** via Modal dashboard

---

## ❓ Troubleshooting

### "Secret not found"
- Make sure you're in the correct Modal workspace
- Check: `modal workspace list`
- Switch: `modal workspace switch your-workspace`

### "Volume not found"
- Create volumes first: `modal volume create ...`
- Verify: `modal volume list`

### "Permission denied"
- Check your HuggingFace token has read access
- Verify WandB API key is correct

---

## 📞 Need Help?

- Modal Docs: https://modal.com/docs
- WandB Docs: https://docs.wandb.ai
- Check logs: `modal app logs finetune-prod`

