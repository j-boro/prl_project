# prl_project – Etap 1: wizja komputerowa i planowanie zrzutu

Program wykrywa namioty i manekiny na zdjęciach lotniczych, wyznacza ich współrzędne WGS84,
łączy wielokrotne detekcje tego samego obiektu w jedną pozycję i oblicza punkty zrzutu ładunku.

## Instalacja

Dataset powinien znajdować się obok repozytorium, w `../dataset` (`train_data`, `zdjecia2`, `zdjecia3`).

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
```

## Uruchomienie

Repozytorium zawiera wytrenowane wagi modelu i wyniki każdego ze skryptów.

Skrypty uruchamia się w podanej kolejności. Każdy czyta wynik poprzedniego kroku z katalogu `output/`.

| Skrypt | Działanie | Wynik |
|---|---|---|
| `train.py` | dostrojenie modelu YOLO11s na `train_data` | `model/best.pt` i wykresy w `model/` |
| `detect.py` | detekcja na wszystkich zdjęciach testowych | `output/detections.csv` |
| `locate.py` | piksel → (lat, lon) dla każdej detekcji | `output/detections_geo.csv` |
| `merge.py` | łączenie powtórzonych detekcji (DBSCAN) | `output/targets.csv` |
| `drop.py` | symulacja spadku ładunku i punkty zrzutu | `output/drop_points.csv` |
| `mosaic.py` | mapa każdego lotu złożona z jego własnych zdjęć | `output/mosaic_<folder>.png` |
| `make_map.py` | mapa 2D: satelita + mapy ze zdjęć, trasa lotu, cele, punkty zrzutu | `output/map.html` |
| `view3d.py` | interaktywny widok 3D: mapa ze zdjęć, trasa lotu, podejście i tor spadku ładunku | `output/view3d_<folder>.html` |

```bash
.venv/bin/python train.py      # można pominąć, gotowy model jest w model/best.pt
for s in detect locate merge drop mosaic make_map view3d; do .venv/bin/python $s.py; done
```

Wszystkie parametry (kamera, wysokość, progi, ładunek) są w `config.py`.
Wszystkie skrypty zapisują logi do `output/stage1.log` w formacie `czas | moduł | poziom | komunikat`.

## Metody

**Detekcja.** Wstępnie wytrenowany model YOLO11s (Ultralytics) dostrojony na dostarczonym zbiorze danych
(2 klasy: mannequin, tent). Rozmiar obrazu 960, ponieważ obiekty są małe.

**Geolokalizacja** (`geo.py`). Sensor AR0234: 1920×1200 px, piksel 3 µm, obiektyw
8 mm, więc ogniskowa wynosi 8 / 0,003 = 2667 px. Dla środka ramki detekcji:
1. wyznaczenie promienia przechodzącego przez ten piksel w układzie kamery,
2. przejście do układu samolotu (kamera skierowana w dół, prawa krawędź obrazu = nos samolotu),
3. obrót do układu North-East-Down macierzą obrotu z kątów roll/pitch/yaw z telemetrii,
4. przecięcie z płaskim terenem położonym `alt_msl_m − GROUND_ELEVATION_M` poniżej samolotu,
5. zamiana przesunięcia północ/wschód z metrów na stopnie i dodanie do pozycji samolotu.

Założenia i sposób ich sprawdzenia:
- *Orientacja kamery.* Przy locie po prostej teren przesuwa się między kolejnymi zdjęciami zawsze wzdłuż
  osi x obrazu, więc prawa krawędź obrazu wskazuje nos samolotu.
- *Kąty orientacji.* Żółty znak X jest widoczny na 27 zdjęciach z kątem pitch od −3° do −28°. Jego
  wyznaczone pozycje zgadzają się z dokładnością ok. 2 m (mediana) i 3,2 m (najgorszy przypadek). Bez
  uwzględnienia roll/pitch rozrzut sięga 21 m. Na wszystkich tych zdjęciach samolot leci w tym samym
  kierunku, więc ten test nie wykrywa *stałego* błędu kątów.
- *Przesunięcie montażu kamery.* Kamera nie jest idealnie wyrównana z autopilotem,
  który mierzy roll i pitch. Wyszło to w `zdjecia2`: ten sam namiot i ten sam manekin były widziane raz
  w locie na zachód i raz na wschód i zostały umieszczone ok. 25 m od siebie, z oboma przesunięciami
  równoległymi (błąd zmienia znak razem z kierunkiem lotu). Poprawki dobrano, próbując różnych wartości
  roll/pitch, aż obie pary trafiły w to samo miejsce, a droga na mapie ze zdjęć (`mosaic.py`) stała się
  ciągła: roll −13° i pitch +4,5° (para namiotów z 27 m do 0,4 m, para manekinów z 26 m do 2,3 m).
- *Maksymalna wysokość.* Pod koniec `zdjecia2` samolot wznosi się do ok. 100 m. Pojedyncze detekcje z tego
  fragmentu mają rozrzut do ok. 19 m (błędy kątów rosną z wysokością), dlatego zdjęcia powyżej 70 m
  (`MAX_ALTITUDE_M`) są pomijane.

**Łączenie detekcji** (`merge.py`). Dwa foldery testowe to osobne loty, więc każdy jest przetwarzany
oddzielnie. W obrębie folderu detekcje tej samej klasy są grupowane algorytmem DBSCAN (scikit-learn)
na odległościach w metrach (`eps` = 8 m). Grupy z mniej niż 2 detekcjami są traktowane jako fałszywe
alarmy. Pozycja grupy to mediana jej punktów.

**Model zrzutu** (`drop.py`). Ładunek startuje z prędkością samolotu i spada pod wpływem grawitacji
i oporu powietrza proporcjonalnego do kwadratu prędkości (F = ½ρC<sub>d</sub>Av²). Ruch jest symulowany
metodą Eulera z krokiem 0,01 s aż do zetknięcia z ziemią. Przebyta odległość pozioma wyznacza punkt
zrzutu: tyle metrów przed celem, wzdłuż kierunku podejścia.

**Mapa ze zdjęć** (`mosaic.py`). Cztery narożniki każdego zdjęcia są rzutowane na teren tą samą funkcją
`pixel_to_latlon()`, której używają detekcje. Zdjęcie płaskiego terenu przechodzi na mapę przez
przekształcenie perspektywiczne (macierz 3×3), które OpenCV wyznacza z 4 par narożników
(`cv2.getPerspectiveTransform`) i stosuje funkcją `cv2.warpPerspective`. Późniejsze zdjęcia są rysowane
na wcześniejszych.

**Widok 3D** (`view3d.py`). Scena Plotly w metrach od środka mapy. Podłożem jest mapa ze zdjęć. Zarejestrowana
trasa lotu jest rysowana na wysokości `alt_msl_m − 85 m`. Dla każdego celu: planowane podejście na 50 m,
punkt zrzutu i tor spadku ładunku z `simulate_fall()`. Trasa lotu pochodzi z danych, podejście i punkty
zrzutu są wyznaczone przez nas.

## Wyniki

Cele (`output/targets.csv`). Każdy cel został sprawdzony na wycinkach zdjęć.

| Lot | Klasa | Szerokość | Długość | Obserwacje |
|---|---|---|---|---|
| zdjecia2 | mannequin | 52.2388104 | 16.2350284 | 7 |
| zdjecia2 | tent | 52.2386874 | 16.2343020 | 6 |
| zdjecia3 | mannequin | 52.2385248 | 16.2344103 | 4 |
| zdjecia3 | tent | 52.2387189 | 16.2346371 | 3 |

Punkty zrzutu dla 50 m, 15 m/s i kierunku podejścia 0° (północ): ładunek spada 3,62 s i przelatuje 38,5 m
do przodu, więc każdy punkt zrzutu leży 38,5 m na południe od celu. Wszystkie punkty są w
`output/drop_points.csv`.

Detektor na wydzielonym zbiorze testowym z `train_data`: mAP50 = 0,945, mAP50-95 = 0,723
(namiot 0,997 / 0,847, manekin 0,892 / 0,599).

## Biblioteki zewnętrzne

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) – model detekcji i trening
- [NumPy](https://numpy.org) – obliczenia
- [scikit-learn](https://scikit-learn.org) – DBSCAN
- [OpenCV](https://opencv.org) – przekształcenia perspektywiczne, operacje na obrazach
- [folium](https://python-visualization.github.io/folium/) – mapa 2D
- [Plotly](https://plotly.com/python/) – widok 3D
- [Pillow](https://python-pillow.org) – redukcja kolorów obrazu
