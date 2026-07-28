from pathlib import Path


path = Path("data") / "UCF11_updated_mpg.rar"
data = path.read_bytes()[:256]
print(path.stat().st_size)
print(repr(data[:128]))
print(data[:128].hex())
