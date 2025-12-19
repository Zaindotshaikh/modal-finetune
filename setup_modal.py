"""
Modal Setup and Verification Script
This script helps you set up Modal connection and verify everything is ready.
"""

import sys
import subprocess
import os

def check_python_version():
    """Check if Python version is compatible with Modal"""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major != 3:
        print("❌ Python 3 is required")
        return False
    
    if version.minor < 11:
        print("❌ Python 3.11 or higher is required")
        print("   Please install Python 3.11 or 3.12")
        return False
    
    if version.minor >= 14:
        print("❌ Python 3.14+ is not supported by Modal")
        print("   Please use Python 3.11 or 3.12")
        print("   Try: python3.12 -m venv venv")
        return False
    
    print("✅ Python version is compatible")
    return True

def check_venv():
    """Check if virtual environment is activated"""
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Virtual environment is activated")
        return True
    else:
        print("⚠️  Virtual environment is NOT activated")
        print("   Please run: .\\venv\\Scripts\\Activate.ps1 (Windows PowerShell)")
        print("   Or: venv\\Scripts\\activate.bat (Windows CMD)")
        return False

def check_modal_installed():
    """Check if Modal is installed"""
    try:
        import modal
        print(f"✅ Modal is installed (version: {modal.__version__})")
        return True
    except ImportError:
        print("❌ Modal is not installed")
        print("   Please run: pip install -r requirements.txt")
        return False

def check_modal_auth():
    """Check if Modal is authenticated"""
    try:
        result = subprocess.run(
            ["modal", "token", "show"],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            print("✅ Modal is authenticated")
            return True
        else:
            print("❌ Modal is not authenticated")
            print("   Please run: modal token new")
            return False
    except FileNotFoundError:
        print("❌ Modal CLI not found")
        print("   Please run: pip install modal")
        return False
    except Exception as e:
        print(f"⚠️  Could not verify Modal authentication: {e}")
        print("   Try running: modal token new")
        return False

def check_required_files():
    """Check if required files exist"""
    required_files = [
        "modal_evaluation.py",
        "together_ai_eval_pipeline.py",
        "test.jsonl",
        "requirements.txt"
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file} exists")
        else:
            print(f"❌ {file} is missing")
            all_exist = False
    
    return all_exist

def check_hf_token():
    """Check if HuggingFace token is set"""
    token = os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        print(f"✅ HuggingFace token is set (starts with: {token[:5]}...)")
        return True
    else:
        print("⚠️  HuggingFace token is not set as environment variable")
        print("   (This is optional, but needed for private/gated models)")
        print("   Set with: $env:HUGGINGFACE_TOKEN = 'hf_...' (PowerShell)")
        return False

def main():
    print("=" * 70)
    print("🔍 MODAL SETUP VERIFICATION")
    print("=" * 70)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Virtual Environment", check_venv),
        ("Modal Installation", check_modal_installed),
        ("Modal Authentication", check_modal_auth),
        ("Required Files", check_required_files),
        ("HuggingFace Token", check_hf_token),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n📋 Checking {name}...")
        result = check_func()
        results.append((name, result))
    
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)
    
    all_passed = True
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")
        if not result:
            all_passed = False
    
    print()
    if all_passed:
        print("✅ All checks passed! You're ready to run the pipeline.")
        print("\n🚀 Next step: python together_ai_eval_pipeline.py")
    else:
        print("❌ Some checks failed. Please fix the issues above.")
        print("\n📖 See COMPLETE_SETUP_GUIDE.md for detailed instructions.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

