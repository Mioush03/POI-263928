import csv
from pathlib import Path
import numpy as np
import pyransac3d as pyrsc


def load_s3dis_xyz(filepath: str | Path) -> np.ndarray:
    """
    Wczytuje współrzędne (X, Y, Z) chmury punktów z pliku tekstowego (np. conferenceRoom_1.txt)
    za pomocą standardowego modułu csv.
    """
    points = []

    # Otwieramy plik w trybie tekstowym do odczytu ("r") z kodowaniem UTF-8
    with open(filepath, mode="r", newline="", encoding="utf-8") as f:
        # Pliki S3DIS mają wartości rozdzielone spacją (X Y Z R G B)
        reader = csv.reader(f, delimiter=" ")

        for row in reader:
            # Usuwamy ewentualne puste elementy powstałe przez podwójne spacje
            cleaned = [val for val in row if val.strip() != ""]

            # Interesują nas tylko wiersze zawierające co najmniej 3 współrzędne (X, Y, Z)
            if len(cleaned) >= 3:
                try:
                    # Pobieramy pierwsze 3 kolumny (X, Y, Z) i konwertujemy na liczby zmiennoprzecinkowe;
                    # kolumny kolorów (R, G, B) pomijamy
                    x = float(cleaned[0])
                    y = float(cleaned[1])
                    z = float(cleaned[2])
                    points.append([x, y, z])
                except ValueError:
                    # Jeśli linia zawiera nagłówek tekstowy zamiast liczb, bezpiecznie ją pomijamy
                    continue

    # Zamieniamy listę punktów na dwuwymiarową tablicę NumPy o wymiarach (N, 3)
    return np.asarray(points, dtype=float)


def save_xyz(filepath: str | Path, points: np.ndarray) -> None:
    """
    Zapisuje tablicę punktów (N, 3) do pliku tekstowego w formacie .xyz (kolumny: X Y Z).
    """
    # fmt="%.6f" zapisuje współrzędne z dokładnością do 6 miejsc po przecinku
    np.savetxt(filepath, points, fmt="%.6f", delimiter=" ")


def classify_normal(
    normal: np.ndarray,
    horizontal_z_threshold: float = 0.85,
    vertical_z_threshold: float = 0.15,
) -> str:
    """
    Określa, czy płaszczyzna jest pozioma czy pionowa, analizując wektor normalny [nx, ny, nz].
    W przyjętym układzie współrzędnych oś Z skierowana jest pionowo w górę.
    """
    # Obliczamy długość (normę euklidesową) wektora normalnego
    norm_len = np.linalg.norm(normal)
    if norm_len == 0:
        return "nieokreślona"

    # Normalizujemy wektor normalny tak, aby miał długość równą 1
    n_unit = normal / norm_len

    # Bierzemy wartość bezwzględną składowej Z (cosinus kąta między normalną a osią pionową Z)
    nz = abs(float(n_unit[2]))

    # Jeśli |nz| jest bliskie 1, wektor normalny wskazuje w górę/w dół -> płaszczyzna jest pozioma (np. podłoga, sufit)
    if nz >= horizontal_z_threshold:
        return "pozioma"

    # Jeśli |nz| jest bliskie 0, wektor normalny leży w płaszczyźnie XY -> płaszczyzna jest pionowa (np. ściana)
    if nz <= vertical_z_threshold:
        return "pionowa"

    # W przeciwnym razie płaszczyzna jest nachylona pod kątem pośrednim
    return "pochylona / pośrednia"


def extract_planes_iterative(
    cloud: np.ndarray,
    num_iterations: int = 6,
    thresh: float = 0.03,
    max_iterations_ransac: int = 1000,
    output_dir: str | Path = "extracted_planes",
) -> None:
    """
    Przeprowadza procedurę iteracyjnego dopasowania płaszczyzn za pomocą algorytmu RANSAC:
    1. Szuka dominującej płaszczyzny w aktualnej chmurze punktów.
    2. Zapisuje punkty należące do tej płaszczyzny (inliery) do osobnego pliku .xyz.
    3. Usuwa te punkty z chmury roboczej, aby w kolejnej iteracji znaleźć następną płaszczyznę.
    """
    # Tworzymy folder wyjściowy na wyekstrahowane płaszczyzny (jeśli jeszcze nie istnieje)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Pracujemy na kopii chmury, aby nie modyfikować oryginalnych danych w pamięci
    remaining_cloud = cloud.copy()

    # Inicjalizujemy model płaszczyzny z biblioteki pyransac3d
    plane_model = pyrsc.Plane()

    # Pętla wykonująca K iteracji (zgodnie z zadaniem K = 6)
    for k in range(1, num_iterations + 1):
        # Do wyznaczenia płaszczyzny w 3D potrzeba minimum 3 niewspółliniowych punktów
        if len(remaining_cloud) < 3:
            print(f"Iteracja {k}: za mało punktów w chmurze ({len(remaining_cloud)}), przerwano.")
            break

        # Dopasowanie płaszczyzny metodą RANSAC:
        # - thresh: maksymalna odległość punktu od płaszczyzny (w metrach), aby uznać go za inlier (np. 0.03 m = 3 cm)
        # - maxIteration: liczba losowań trójek punktów w poszukiwaniu najlepszego dopasowania
        # Funkcja zwraca:
        # - equation: współczynniki [a, b, c, d] równania płaszczyzny ax + by + cz + d = 0
        # - inliers: indeksy punktów z remaining_cloud leżących na tej płaszczyźnie
        equation, inliers = plane_model.fit(
            remaining_cloud,
            thresh=thresh,
            maxIteration=max_iterations_ransac,
        )

        # Upewniamy się, że indeksy inlierów są jednowymiarową tablicą liczb całkowitych
        inliers_arr = np.asarray(inliers, dtype=int).ravel()

        # Jeśli nie udało się dopasować żadnej płaszczyzny, przerywamy pętlę
        if inliers_arr.size == 0:
            print(f"Iteracja {k}: nie znaleziono płaszczyzny.")
            break

        # Wyciągamy z chmury roboczej wyłącznie punkty należące do wykrytej płaszczyzny
        plane_points = remaining_cloud[inliers_arr]

        # Odczytujemy parametry równania płaszczyzny ax + by + cz + d = 0
        a, b, c, d = equation

        # Wektor [a, b, c] jest wektorem normalnym (prostopadłym) do wykrytej płaszczyzny
        normal = np.array([a, b, c], dtype=float)
        norm_len = np.linalg.norm(normal)
        unit_normal = normal / norm_len if norm_len > 0 else normal

        # Sprawdzamy, czy wykryta płaszczyzna jest pozioma czy pionowa
        orientation = classify_normal(unit_normal)

        # Zapisujemy punkty bieżącej płaszczyzny do osobnego pliku .xyz (np. plane_1.xyz)
        plane_file = out_path / f"plane_{k}.xyz"
        save_xyz(plane_file, plane_points)

        # Tworzymy maskę logiczną (True dla wszystkich punktów) i oznaczamy inliery jako False,
        # aby usunąć punkty już dopasowanej płaszczyzny przed kolejną iteracją
        mask_keep = np.ones(len(remaining_cloud), dtype=bool)
        mask_keep[inliers_arr] = False
        remaining_cloud = remaining_cloud[mask_keep]

        # Wypisujemy podsumowanie bieżącej iteracji w konsoli
        print(f"--- Iteracja {k} / {num_iterations} ---")
        print(f"Liczba punktów płaszczyzny: {len(plane_points)} | Pozostało w chmurze: {len(remaining_cloud)}")
        print(f"Równanie płaszczyzny: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")
        print(f"Wektor normalny (znormalizowany): [{unit_normal[0]:.4f}, {unit_normal[1]:.4f}, {unit_normal[2]:.4f}]")
        print(f"Orientacja: {orientation}")
        print(f"Zapisano do: {plane_file}\n")


def main() -> None:
    # Ścieżka do pliku z chmurą punktów ze zbioru S3DIS
    input_file = Path("Lab2/conferenceRoom_1.txt")

    # Sprawdzamy, czy plik istnieje, zanim spróbujemy go otworzyć
    if not input_file.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku '{input_file.resolve()}'. "
            "Umieść conferenceRoom_1.txt w folderze roboczym lub zaktualizuj ścieżkę input_file."
        )

    # Krok 1: Wczytanie punktów 3D z pliku tekstowego
    cloud = load_s3dis_xyz(input_file)
    print(f"Wczytano {len(cloud)} punktów z pliku {input_file.name}.\n")

    # Krok 2: Iteracyjna ekstrakcja K = 6 głównych płaszczyzn z pomieszczenia
    extract_planes_iterative(
        cloud=cloud,
        num_iterations=6,
        thresh=0.03,
        max_iterations_ransac=1000,
        output_dir="Lab2/extracted_planes",
    )


# Punkt startowy skryptu (uruchamia funkcję main() tylko wtedy, gdy plik jest uruchamiany bezpośrednio)
if __name__ == "__main__":
    main()