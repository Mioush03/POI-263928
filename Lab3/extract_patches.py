from pathlib import Path
from PIL import Image


def extract_texture_patches(
    input_root: str | Path,
    output_root: str | Path,
    patch_size: int = 128,
    max_patches_per_image: int | None = None,
) -> None:
    """
    Wczytuje obrazy z podfolderów input_root/<kategoria>/, wycina próbki
    o rozmiarze patch_size x patch_size i zapisuje je w output_root/<kategoria>/.
    """
    in_path = Path(input_root)
    out_path = Path(output_root)
    out_path.mkdir(parents=True, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for category_dir in sorted(in_path.iterdir()):
        if not category_dir.is_dir():
            continue

        category_name = category_dir.name
        target_dir = out_path / category_name
        target_dir.mkdir(parents=True, exist_ok=True)

        patch_counter = 0
        for img_path in sorted(category_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in valid_exts:
                continue

            with Image.open(img_path) as img:
                img = img.convert("RGB")
                width, height = img.size

                if width < patch_size or height < patch_size:
                    print(f"Pominięto {img_path.name} ({width}x{height}) — mniejszy niż {patch_size}x{patch_size}.")
                    continue

                saved_from_image = 0
                for top in range(0, height - patch_size + 1, patch_size):
                    for left in range(0, width - patch_size + 1, patch_size):
                        box = (left, top, left + patch_size, top + patch_size)
                        patch = img.crop(box)

                        patch_counter += 1
                        saved_from_image += 1
                        out_file = target_dir / f"{img_path.stem}_p{patch_counter:04d}.png"
                        patch.save(out_file)

                        if max_patches_per_image is not None and saved_from_image >= max_patches_per_image:
                            break
                    if max_patches_per_image is not None and saved_from_image >= max_patches_per_image:
                        break

        print(f"Kategoria '{category_name}': zapisano {patch_counter} próbek ({patch_size}x{patch_size}).")


if __name__ == "__main__":
    extract_texture_patches(
        input_root="Lab3/raw_textures",
        output_root="Lab3/patches_128",
        patch_size=128,
    )