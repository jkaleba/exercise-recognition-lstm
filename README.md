# exercise-recognition-lstm

Rozpoznawanie ćwiczeń z pozy YOLO

Projekt klasyfikuje okna ruchu do 16 klas. Zgodnie z [planem](plan.md) porównuje MLP z agregacją przez średnią, LSTM na punktach pozy i MLP z LSTM. Wektorem wejściowym klatki są znormalizowane pozycje XY i maski widoczności 17 punktów. Numery klatek służą do łączenia danych i sprawdzania ciągłości.

## Uruchomienie

W katalogu projektu umieść dostarczone archiwum `RB_students_CV_2026.zip`. Polecenia czytają CSV bez rozpakowywania całego ZIP-a.

```powershell
python -m pip install -r requirements.txt
python -m exercise_recognition prepare
python -m unittest discover -s tests -v
python -m exercise_recognition train
python -m exercise_recognition evaluate
python -m exercise_recognition demo
```

Polecenie treningu domyślnie wykonuje pełny eksperyment z limitem 50 epok i cierpliwością 8 epok. Uruchomienie z tymi samymi ustawieniami wznawia pracę od zakończonych prób. Do oddzielnego przebiegu użyj `--run-dir` i przekaż ten sam katalog do ewaluacji i demonstracji. Opcje `--device cpu`, `--device cuda` i `--threads` pozwalają wybrać środowisko obliczeniowe. Szybki przebieg techniczny można uruchomić przez `train --epochs 1 --run-dir outputs/smoke`.

## Wyniki

| Katalog | Zawartość |
|---|---|
| `outputs/data` | `audit.json`, `video_audit.jpg`, `manifest.json`, indeksy okien 16 i 32 oraz cache cech |
| `outputs/run` | Próby długości i ważenia, wagi pięciu przebiegów dla każdego modelu, wyniki walidacji grupowej oraz trzy wagi końcowe |
| `outputs/evaluate` | `report.md`, `metrics.json`, predykcje testowe, macierze pomyłek, przebiegi ciągłe oraz trajektorie przykładowego błędu |
| `outputs/demo` | MP4 z nałożonym szkieletem, etykietą i predykcją oraz CSV decyzji dla AVI |

Arkusz `video_audit.jpg` przedstawia sprawdzone klatki oraz granice etykiet. Pierwsza klatka AVI ma numer 1 w CSV. Dostarczony AVI jest wykadrowany do 488×598, a jego markery YOLO są zgodne z przeliczeniem współrzędnych CSV na płótno 800×600 z początkiem w lewym górnym rogu. Para `(0, 0)` odpowiada brakowi markera i jest maskowana. To przeliczenie służy wyłącznie do narysowania nakładki.

Manifest grupuje pliki po prefiksie nagrania. Po odłożeniu trzech grup pierwsza próba dzieli pozostałe na 14 grup treningowych i 3 walidacyjne. Pięć podziałów grupowych używa wybranej długości i tego samego ważenia dla trzech modeli. Końcowe modele uczą się na wszystkich 17 grupach rozwojowych przez medianę najlepszych epok danego modelu. Film 007 należy do zbioru rozwojowego i początkowej części treningowej.

W przebiegu ciągłym decyzje wypadają co 8 klatek, w fazie wyznaczonej przez koniec pierwszego potencjalnego okna z pozy. Siatka obejmuje luki i rozgrzewkę. Predykcja pojawia się po zebraniu pełnego ciągłego okna. Numer `0` w pliku przebiegu oznacza brak predykcji lub adnotacji w odpowiedniej kolumnie, a etykieta `-1` oznacza przerwę. Model z pełnym oknem zawsze zwraca jedną z klas 1–16.
