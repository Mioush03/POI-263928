import numpy as np


def save_xyz(filename: str, points: np.ndarray) -> None:
    """Zapisuje tablicę punktów (N, 3) do pliku tekstowego .xyz (format: x y z)."""
    np.savetxt(filename, points, fmt="%.6f", delimiter=" ")


def generate_horizontal_plane(
    width_x: float = 4.0,
    length_y: float = 6.0,
    z_level: float = 0.0,
    num_points: int = 5000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Płaska pozioma powierzchnia ograniczona w X i Y, stałe Z."""
    rng = rng or np.random.default_rng()
    x = rng.uniform(-width_x / 2.0, width_x / 2.0, size=num_points)
    y = rng.uniform(-length_y / 2.0, length_y / 2.0, size=num_points)
    z = np.full(num_points, z_level, dtype=float)
    return np.column_stack((x, y, z))


def generate_vertical_plane(
    width_x: float = 4.0,
    height_z: float = 2.5,
    y_level: float = 3.0,
    z_min: float = 0.0,
    num_points: int = 5000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Płaska pionowa powierzchnia ograniczona w X i Z, stałe Y."""
    rng = rng or np.random.default_rng()
    x = rng.uniform(-width_x / 2.0, width_x / 2.0, size=num_points)
    y = np.full(num_points, y_level, dtype=float)
    z = rng.uniform(z_min, z_min + height_z, size=num_points)
    return np.column_stack((x, y, z))


def generate_cylinder_surface(
    radius: float = 1.0,
    height_z: float = 2.5,
    z_min: float = 0.0,
    center_xy: tuple[float, float] = (0.0, 0.0),
    num_points: int = 5000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Powierzchnia boczna cylindra o zadanym promieniu i wysokości (oś cylindra wzdłuż Z)."""
    rng = rng or np.random.default_rng()
    theta = rng.uniform(0.0, 2.0 * np.pi, size=num_points)
    cx, cy = center_xy
    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)
    z = rng.uniform(z_min, z_min + height_z, size=num_points)
    return np.column_stack((x, y, z))


def main() -> None:
    rng = np.random.default_rng(seed=42)

    plane_h = generate_horizontal_plane(width_x=4.0, length_y=6.0, z_level=0.0, num_points=6000, rng=rng)
    plane_v = generate_vertical_plane(width_x=4.0, height_z=2.5, y_level=3.0, z_min=0.0, num_points=5000, rng=rng)
    cylinder = generate_cylinder_surface(radius=1.0, height_z=2.5, z_min=0.0, center_xy=(0.0, 0.0), num_points=6000, rng=rng)

    save_xyz("powierzchnia_pozioma.xyz", plane_h)
    save_xyz("powierzchnia_pionowa.xyz", plane_v)
    save_xyz("cylinder.xyz", cylinder)

    # Opcjonalnie: wspólny plik do szybkiego podglądu całej sceny naraz
    all_points = np.vstack((plane_h, plane_v, cylinder))
    save_xyz("wszystkie_chmury.xyz", all_points)

    print("Wygenerowano pliki .xyz pomyślnie.")


if __name__ == "__main__":
    main()