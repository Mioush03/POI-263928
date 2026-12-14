from pathlib import Path
import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops
from skimage.io import imread
from skimage.util import img_as_ubyte


PROPERTIES = [
    "dissimilarity",
    "correlation",
    "contrast",
    "energy",
    "homogeneity",
    "ASM",
]
DISTANCES = [1, 3, 5]
ANGLES_DEG = [0, 45, 90, 135]
ANGLES_RAD = [np.deg2rad(a) for a in ANGLES_DEG]
LEVELS = 64  # 5 bitów -> 2^5 = 64 poziomy jasności (0..63)


def to_5bit_grayscale(image: np.ndarray) -> np.ndarray:
    """Zamienia obraz na skalę szarości i redukuje głębię do 5 bitów (wartości 0..63)."""
    if image.ndim == 3:
        # Jeśli obraz ma kanał alfa (RGBA), bierzemy tylko pierwsze 3 kanały
        gray = rgb2gray(image[..., :3])
        gray_uint8 = img_as_ubyte(gray)
    else:
        gray_uint8 = img_as_ubyte(image)

    # Redukcja z 8 bitów (0..255) do 5 bitów (0..63): dzielenie całkowite przez 4
    return (gray_uint8 // 4).astype(np.uint8)


def extract_patch_features(patch_quantized: np.ndarray) -> dict[str, float]:
    """Oblicza cechy GLCM dla pojedynczej próbki o poziomach jasności 0..63."""
    glcm = graycomatrix(
        patch_quantized,
        distances=DISTANCES,
        angles=ANGLES_RAD,
        levels=LEVELS,
        symmetric=True,
        normed=True,
    )

    features: dict[str, float] = {}
    for prop in PROPERTIES:
        # Kształt tablicy wynikowej: (len(DISTANCES), len(ANGLES_RAD))
        vals = graycoprops(glcm, prop)
        for d_idx, dist in enumerate(DISTANCES):
            for a_idx, angle in enumerate(ANGLES_DEG):
                col_name = f"{prop}_d{dist}_a{angle}"
                features[col_name] = float(vals[d_idx, a_idx])

    return features


def build_feature_dataset(patches_root: str | Path, output_csv: str | Path) -> pd.DataFrame:
    """Przetwarza wszystkie próbki tekstur i zapisuje macierz cech do pliku CSV."""
    root_path = Path(patches_root)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    rows: list[dict[str, object]] = []

    for category_dir in sorted(root_path.iterdir()):
        if not category_dir.is_dir():
            continue

        label = category_dir.name
        for img_path in sorted(category_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in valid_exts:
                continue

            img = imread(img_path)
            quantized = to_5bit_grayscale(img)
            feat_dict = extract_patch_features(quantized)
            feat_dict["label"] = label
            rows.append(feat_dict)

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Zapisano {len(df)} wektorów cech ({df.shape[1] - 1} cech + etykieta) do '{output_csv}'.")
    return df


if __name__ == "__main__":
    build_feature_dataset(
        patches_root="Lab3/patches_128",
        output_csv="Lab3/texture_features.csv",
    )