"""Download and verify the upstream LeIsaac assets used in the project scene."""

import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1] / "sim" / "vendor" / "leisaac"
REVISION = "6c35af0af55506eb75c5592930134d4af44e8341"
REPOSITORY = "https://huggingface.co/LightwheelAI/leisaac_env"
TABLE = "assets/scenes/table_with_cube"
FILES = {
    "assets/robots/so101_follower.usd": "64a877c3b82cdc4a48ab8a1f321a2dd3ef7c55d4b10bce222b58c530d978ae58",
    f"{TABLE}/scene.usd": "654443f27a55bdf8ce07bd8fb1c60dec14bd7de230304056c185b4f90fb05cbc",
    f"{TABLE}/textures/light_wood_planks_0.png": "967be64bdb170d36283bc43c2ae5d525ec88f78bc837dc7d0efc9a28d68caad1",
    f"{TABLE}/cube/cube.usd": "720f577f81d6b5e8ebe6510a7cf492b117dfd265b402ac62e9892a2cbfb2e628",
    f"{TABLE}/cube/texture/T_BuildingBlock003_BC001.png": "1c53aa97cd54a8b228c2581fb6456999b080550ea6b129192e73eea15a841ba8",
    f"{TABLE}/cube/texture/T_BuildingBlock003_ORM001.png": "402eb0946bb0e9be0a3bf715c5e92baa1b9bc52799b176d6367e1f33827d153b",
}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> None:
    for name, expected in FILES.items():
        destination = ROOT / name
        if destination.is_file() and digest(destination) == expected:
            print(f"Verified {name}", flush=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
            download = Path(tmp.name)
        try:
            print(f"Downloading {name}", flush=True)
            with urlopen(f"{REPOSITORY}/resolve/{REVISION}/{name}", timeout=90) as response:
                with download.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if digest(download) != expected:
                raise RuntimeError(f"SHA256 mismatch for {name}")
            download.replace(destination)
        finally:
            download.unlink(missing_ok=True)
    print(f"LeIsaac assets are ready in {ROOT}", flush=True)


if __name__ == "__main__":
    main()
