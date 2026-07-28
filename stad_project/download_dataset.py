import os
import shutil
import subprocess
import sys

import requests
import urllib3
from tqdm import tqdm


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOCAL_UNRAR = os.path.join(BASE_DIR, "tools", "unrarw64.exe")
LOCAL_7ZA = os.path.join(BASE_DIR, "tools", "7z2601-extra", "x64", "7za.exe")
ARCHIVE_PATH = os.path.join(DATA_DIR, "UCF11_updated_mpg.rar")
PRIMARY_URL = "https://www.crcv.ucf.edu/data/UCF11_updated_mpg.rar"
FALLBACK_URL = "http://crcv.ucf.edu/data/UCF11_updated_mpg.rar"
CLASS_NAMES = [
    "basketball",
    "biking",
    "diving",
    "golf_swing",
    "horse_riding",
    "soccer_juggling",
    "swing",
    "tennis_swing",
    "trampoline_jumping",
    "volleyball_spiking",
    "walking",
]


def class_dirs_exist():
    return all(os.path.isdir(os.path.join(DATA_DIR, class_name)) for class_name in CLASS_NAMES)


def missing_class_dirs():
    return [name for name in CLASS_NAMES if not os.path.isdir(os.path.join(DATA_DIR, name))]


def download_with_progress(url, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
    except requests.exceptions.SSLError:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        response = requests.get(url, stream=True, timeout=60, verify=False)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    downloaded_mb = 0.0
    with open(destination, "wb") as handle:
        with tqdm(total=total, unit="B", unit_scale=True, desc="Downloading UCF11") as progress:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    progress.update(len(chunk))
                    downloaded_mb += len(chunk) / (1024 * 1024)
                    progress.set_postfix_str(f"{downloaded_mb:.1f} MB")


def run_command(command):
    try:
        completed = subprocess.run(command, cwd=BASE_DIR, check=False)
        return completed.returncode == 0
    except OSError:
        return False


def extract_with_rarfile():
    try:
        import rarfile

        rf = rarfile.RarFile(ARCHIVE_PATH)
        rf.extractall(DATA_DIR)
        return True
    except Exception as exc:
        print(f"rarfile extraction failed: {exc}")
        return False


def extract_archive():
    unrar = shutil.which("unrar")
    if unrar is None and os.path.exists(LOCAL_UNRAR):
        unrar = LOCAL_UNRAR
    seven_zip = shutil.which("7z") or shutil.which("7za")
    if seven_zip is None and os.path.exists(LOCAL_7ZA):
        seven_zip = LOCAL_7ZA

    if unrar:
        if run_command([unrar, "x", "-o+", ARCHIVE_PATH, f"{DATA_DIR}{os.sep}"]):
            return

    if seven_zip:
        if run_command([seven_zip, "x", ARCHIVE_PATH, f"-o{DATA_DIR}", "-y"]):
            return

    if extract_with_rarfile():
        return

    raise RuntimeError(
        "Could not extract data/UCF11_updated_mpg.rar. Install 7-Zip or unrar, then rerun download_dataset.py."
    )


def flatten_if_needed():
    nested = os.path.join(DATA_DIR, "UCF11_updated_mpg")
    if os.path.isdir(nested):
        for class_name in CLASS_NAMES:
            source = os.path.join(nested, class_name)
            target = os.path.join(DATA_DIR, class_name)
            if os.path.isdir(source) and not os.path.exists(target):
                shutil.move(source, target)


def main():
    print("\n[STEP 1] Checking dataset folders...")
    os.makedirs(DATA_DIR, exist_ok=True)
    if class_dirs_exist():
        print("UCF11 is already extracted. Skipping download.")
        return

    print("\n[STEP 2] Downloading UCF11 dataset...")
    if os.path.exists(ARCHIVE_PATH) and os.path.getsize(ARCHIVE_PATH) > 0:
        print("Archive already exists. Skipping download.")
    else:
        last_error = None
        for url in (PRIMARY_URL, FALLBACK_URL):
            try:
                print(f"Trying: {url}")
                download_with_progress(url, ARCHIVE_PATH)
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                print(f"Download failed: {exc}")

        if last_error is not None:
            raise RuntimeError(f"All UCF11 download attempts failed: {last_error}")

    print("\n[STEP 3] Extracting UCF11 dataset...")
    extract_archive()
    flatten_if_needed()

    print("\n[STEP 4] Verifying extraction...")
    missing = missing_class_dirs()
    if missing:
        print("Missing class folders:")
        for name in missing:
            print(f"  {name}")
        sys.exit(1)

    print("UCF11 dataset is ready.")


if __name__ == "__main__":
    main()
