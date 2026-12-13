# 10. Rozpoznawanie ćwiczeń w oparciu o cechy „deep” oraz sieć LSTM

## Cel projektu

Zbudować klasyfikator, który na podstawie krótkiej sekwencji ruchu wskazuje jedno z 16 ćwiczeń. Wejściem będą punkty ciała wyznaczone przez YOLO Pose. Uczony koder przekształci pozycję ciała w każdej klatce w wektor cech „deep”, a sieć LSTM wykorzysta kolejność tych wektorów do klasyfikacji ćwiczenia. Główne pytanie eksperymentalne brzmi, czy informacja o kolejności klatek poprawia rozpoznawanie na nagraniach pominiętych podczas treningu.

## Dane dostępne w archiwum

| Zasób w `RB_students_CV_2026.zip` | Zawartość | Konsekwencja dla implementacji |
|---|---|---|
| `label_yolo_csv/yolo_pose_csv/*.csv` | 22 pliki z kolumnami `frame_number,landmark,x,y,z`. W zbiorze występuje 17 nazw punktów ciała, a `z` ma zawsze wartość 0. | Ustalić wspólną kolejność punktów i korzystać z pozycji 2D. |
| `label_yolo_csv/label/*.csv` | 22 pliki bez nagłówka, łącznie 239 269 wierszy. Pierwsza kolumna zawiera numer klatki, druga ma stałą wartość `-1`, trzecia przyjmuje `-1` oraz identyfikatory od 1 do 16. | Wczytać pola jako liczby całkowite. Przyjąć trzecią kolumnę jako etykietę. W raporcie używać identyfikatorów klas do czasu uzyskania słownika ćwiczeń. |
| `yolo/007_wf30trd1.avi` | Jeden film odpowiadający parze CSV o tej samej nazwie bazowej. | Wykorzystać go do sprawdzenia synchronizacji i demonstracji. CSV wystarczają do treningu na wszystkich nagraniach. |

### Co zmierzono przed wyborem modelu

Po dopasowaniu etykiet do dostępnych numerów klatek pozostają 147 142 klatki z identyfikatorem ćwiczenia 1–16. Poniższe liczby dotyczą całego archiwum, przed podziałem i filtrowaniem jakości punktów. Okna zaczynają się od pierwszej klatki każdego ciągłego odcinka jednej klasy i przesuwają co 8 klatek. Pokrycie oznacza odsetek klatek ćwiczeń należących do co najmniej jednego pełnego okna.

| Długość okna | Liczba okien | Pokrycie klatek ćwiczeń | Najmniejsza liczba nagrań reprezentujących jedną klasę |
|---|---:|---:|---:|
| 16 klatek | 15 131 | 94,73% | 20 |
| 32 klatki | 10 547 | 94,61% | 20 |
| 64 klatki | 2 409 | 53,74% | 10 |

Okno 32-klatkowe daje dwa razy dłuższy kontekst niż 16-klatkowe przy prawie identycznym pokryciu. Klasa 1 zajmuje 3427 z 10 547 takich okien (32,5%), a klasa 6 tylko 418. Dlatego punktem startowym będzie 32 klatki, główną miarą macro-F1, a dodatkowym punktem odniesienia klasyfikator zawsze wskazujący najczęstszą klasę treningową.

W 19 z 22 nagrań pierwsze wystąpienia klas z dostępną pozą układają się kolejno od 1 do 16. W pozostałych trzech kolejność pierwszych wystąpień także jest rosnąca, z pominięciem części klas. To pozwala zgadywać ćwiczenie na podstawie postępu nagrania. Numer klatki, nazwa pliku, procent długości filmu i pozycja okna będą dostępne do audytu, a wejście modelu będzie zawierało wyłącznie cechy pozy. Stan LSTM będzie zerowany na początku każdego okna, także w demonstracji.

## Etapy implementacji

### 1. Połączenie danych i kontrola jakości

- Sparować pliki po pełnej nazwie bazowej, z zachowaniem końcowych podkreśleń. Prefiksy `017` i `019` występują po dwa razy. Punkty pozy i etykiety połączyć po parze `(nagranie, numer klatki)`.
- Zbudować tabelę z jednym wierszem na klatkę i stałą kolejnością 17 punktów. Przed przekształceniem sprawdzić duplikaty klucza `(nagranie, klatka, punkt)`, brakujące punkty, niefinitywne współrzędne oraz częstość par `(0, 0)`. Takie pary występują w CSV. Na filmie sprawdzić, czy odpowiadają niewykrytym punktom.
- Zapisać dla każdego nagrania zakresy klatek, liczbę dopasowań, liczbę pominiętych etykiet i rozkład klas po połączeniu. Przypadkiem kontrolnym jest `016_fd0hyvd1`, gdzie pozy kończą się na klatce 9297, a etykiety na 12820. W `017_j99jnke1` pierwsza pozycja ma numer 52. Zachować oryginalną numerację.
- Sprawdzić na filmie kilka przejść między identyfikatorami. Zapisać jawne założenie o `-1` jako klatce poza ocenianymi ćwiczeniami. Nagrania zawierają również pojedyncze klatki `-1` między odcinkami tej samej klasy. Statystyki długości odcinków posłużą do wyboru długości okna.

### 2. Podział danych przed tworzeniem okien

- Przygotować stały podział grup na trening, walidację i test, orientacyjnie 70/15/15%. Jednostką podziału będzie całe nagranie. Jeżeli dostępne będą identyfikatory osób, grupować po osobie. Do czasu weryfikacji trzymać pliki o tym samym prefiksie w jednej grupie i opisywać wynik jako ocenę na odłożonych nagraniach.
- Zestawić liczebność klas w każdym podzbiorze. Na przykład nagranie `007_wf30trd1` zawiera identyfikatory ćwiczeń 1–14. Dobrać grupy tak, aby trening obejmował wszystkie 16 klas, a po utworzeniu okien sprawdzić także pokrycie walidacji i testu. Zapisać przydział w manifeście i używać go we wszystkich eksperymentach.
- Przy 20 różnych prefiksach odłożyć orientacyjnie 3 grupy do końcowego testu. Na pozostałych 17 wykonać pierwszy przebieg z podziałem 14/3 na trening i walidację. Następnie dla trzech porównywanych architektur przeprowadzić pięciokrotną walidację grupową w obrębie tych 17 grup. Każda grupa rozwojowa trafia raz do walidacji. Zapisać średnią i rozrzut macro-F1 między podziałami oraz różnice wyników modeli na tych samych grupach.

### 3. Reprezentacja klatki i sekwencji

- Dla każdej klatki odjąć od współrzędnych środek bioder i podzielić je przez odległość między środkiem bioder a środkiem barków. Przy brakującym punkcie odniesienia lub zbyt małej skali użyć ostatniej poprawnej transformacji przez maksymalnie trzy kolejne klatki. Przy dłuższej luce lub braku wcześniejszej transformacji przerwać sekwencję.
- Dla każdego punktu dołączyć maskę widoczności. Po normalizacji uzupełnić brakujące współrzędne zerem. Da to 51 wartości na klatkę, po 17 wartości dla `x`, `y` i maski. Regułę dla par `(0, 0)` ustalić w audycie z etapu 1 i zapisać w konfiguracji.
- Jako punkt startowy przyjąć okno 32 kolejnych klatek i krok 8. W treningu i ocenie klasyfikacji ćwiczeń zachować tylko okna z jedną etykietą z zakresu 1–16 we wszystkich klatkach. Przerwać okno na granicy nagrania, luce w numeracji, wartości `-1` lub zmianie ćwiczenia. Etykiety 1–16 odwzorować na indeksy 0–15 na potrzeby funkcji straty.
- Raportować liczbę zachowanych okien i odsetek klatek ćwiczeń objętych co najmniej jednym oknem, również według klasy. Jeżeli krótkie odcinki wypadają z treningu, porównać okna 16 i 32 klatek na walidacji. Zapisać parametry przed oceną testową.

### 4. Modele i trening

| Eksperyment | Architektura | Pytanie |
|---|---|---|
| Model odniesienia | Wspólny dla klatek koder MLP `51 → 128 → 64` z ReLU, średnia wektorów w czasie, warstwa liniowa z 16 wyjściami | Jak skuteczna jest klasyfikacja, gdy model widzi wszystkie pozy w oknie i pomija ich kolejność? |
| LSTM na punktach pozy | Sekwencja 51 wartości na klatkę bezpośrednio na wejściu LSTM z 64 jednostkami, ostatni stan ukryty, dropout 0,2 i warstwa liniowa z 16 wyjściami | Jaki wkład wnosi uczony koder pojedynczej klatki przy zachowaniu tego samego modelu czasowego? |
| Model docelowy | Ten sam typ kodera, sekwencja wektorów 64-wymiarowych, jednokierunkowa LSTM z 64 jednostkami, ostatni stan ukryty, dropout 0,2 i warstwa liniowa z 16 wyjściami | Ile zmienia zastąpienie średniej uczonym modelem czasowym? |

W wariantach z koderem MLP uczyć go razem z klasyfikatorem. Wektor 64 liczb przed agregacją czasową stanowi uczoną reprezentację pojedynczej pozy. Zaimplementować modele w PyTorch. Zacząć od entropii krzyżowej, optymalizatora Adam z krokiem 0,001 i partii 64 okien. Najpierw sprawdzić, czy model potrafi dopasować małą partię treningową. Następnie trenować do 50 epok, zapisując stan o najwyższym walidacyjnym macro-F1 i kończąc po 8 epokach bez poprawy. Porównać architektury na identycznych oknach i podziałach. Zachować konfigurację, ziarno losowe, mapę klas i wagi modelu.

Na pierwszym podziale porównać długości 16 i 32 dla modelu docelowego. Po wyborze długości okna porównać zwykłą stratę z wariantem ważonym odwrotnością pierwiastka z liczby treningowych okien klasy. Ocenić wpływ na macro-F1 i na klasy rzadkie. Do walidacji grupowej przenieść jedną ustaloną długość okna i regułę ważenia dla wszystkich architektur. Dla każdej architektury przyjąć medianę najlepszych numerów epok z pięciu przebiegów, wytrenować model na wszystkich grupach rozwojowych i dopiero wtedy obliczyć wyniki testowe.

### 5. Ocena i demonstracja

- Na odłożonym teście podać macro-F1 jako główną miarę, a obok accuracy, F1 i liczbę okien dla każdej klasy oraz macierz pomyłek. Podać też wyniki według nagrania, ponieważ nakładające się okna z jednego filmu są ze sobą powiązane. Wskazać najczęściej mylone pary ćwiczeń i obejrzeć odpowiadające im trajektorie punktów.
- Przygotować demonstrację na `007_wf30trd1.avi`. Przesuwać okno po dostępnych pozach bez korzystania z etykiet do wyboru okna. Na końcowej klatce każdego okna wyświetlić przewidywany identyfikator ćwiczenia, a obok etykietę z CSV do porównania. Przez pierwsze klatki i po luce pokazywać komunikat o zbieraniu okna. Sprawdzić zgodność numeracji klatek filmu z CSV.
- W raporcie wyraźnie określić zakres wyniku. Metryki dotyczą okien w całości należących do jednego ćwiczenia. Podczas przerw i zmian ćwiczenia demonstracja również zwróci jedną z 16 klas, gdy ma pełne okno pozy. Jeśli film demonstracyjny posłuży do jakościowej kontroli danych, przypisać jego grupę do treningu i użyć innych nagrań do niezależnego testu.
- Wykonać także przebieg ciągły na testowych CSV. Generować okna co 8 klatek, dokładnie jak w demonstracji, a etykiety dołączyć dopiero do gotowych predykcji. Dla końcowych klatek z klasą 1–16 podać macro-F1 oraz odsetek klatek decyzyjnych z dostępną predykcją. Osobno pokazać wyniki we wnętrzu ćwiczenia i w oknach przecinających jego początek. Dla klatek `-1` pokazać na osi czasu zachowanie modelu podczas przerw. Dzięki temu raport odpowie także na pytanie, co zobaczy użytkownik między poprawnie wyciętymi ćwiczeniami.

## Kolejność prac i wyniki etapów

| Etap | Co powstaje | Po czym poznać, że można przejść dalej |
|---|---|---|
| 1. Audyt i wczytywanie | Moduł danych, raport per nagranie, nakładka punktów na kilka klatek AVI | Punkty pokrywają się z sylwetką. Raport wyjaśnia ubytek klatek w pliku 016 i odtwarza liczby okien sprzed filtrowania. |
| 2. Zbiór sekwencji | Manifest grup i indeks okien z nazwą nagrania, zakresem klatek i klasą | Testy sprawdzają rozłączność grup, granice okien i zachowanie normalizacji przy brakach. Jedno okno daje tensor o kształcie `T × 51`. |
| 3. Eksperymenty | Wspólna pętla treningowa, trzy architektury, wyniki walidacji grupowej | Tabela porównuje modele na tych samych grupach, podaje liczbę parametrów i rozrzut wyników. Konfiguracje do końcowego testu są zapisane. |
| 4. Ocena i prezentacja | Raport testowy, macierz pomyłek, przebieg ciągły i film demonstracyjny | Raport odpowiada osobno na pytania o rolę kodera i LSTM. Wyjaśnia przynajmniej jedną pomyłkę na podstawie rzeczywistej sekwencji. |

### Kiedy rozszerzyć projekt

Jeżeli prowadzący przez cechy „deep” rozumie **wektory z warstwy pośredniej sieci przetwarzającej obraz RGB**, trzeba potwierdzić tę interpretację przed implementacją i uzyskać filmy dla pozostałych nagrań. Wtedy dla każdej dostępnej klatki można zapisać wektor z zamrożonego enkodera obrazu, podać sekwencje tych wektorów do LSTM i porównać oba źródła cech na identycznych nagraniach. Dostarczony pojedynczy AVI pozwala sprawdzić taki ekstraktor technicznie. Pełny eksperyment między nagraniami można już przeprowadzić dla reprezentacji uczonych z pozy.

## Kryteria ukończenia

1. Polecenie przygotowania danych odtwarza z ZIP-a raport jakości, manifest podziału i indeks okien. Automatyczna kontrola potwierdza rozłączność grup oraz ciągłość numerów klatek w każdym oknie.
2. Polecenie treningu zapisuje modele trzech architektur. Polecenie ewaluacji odtwarza z zapisanych wag tabelę wyników i macierz pomyłek na tym samym zbiorze testowym.
3. Demonstracja dla dostarczonego AVI działa z tym samym przetwarzaniem pozy co trening. Raport zawiera wynik porównania modeli, pokrycie klas i przykład błędu wraz z odpowiadającym mu fragmentem ruchu.
