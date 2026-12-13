from .data import CLASSES


MODEL_NAMES = {"majority": "Najczęstsza klasa", "mean_mlp": "MLP + średnia",
               "pose_lstm": "LSTM na pozycji", "deep_lstm": "MLP + LSTM"}


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def write_report(output, results, audit, selection, cv, overfit, config):
    length = results["window_length"]
    models = results["test"]
    groups = ", ".join(results["test_groups"])
    coverage = results["coverage"]
    video = audit["video"]
    prep16 = audit["filtered_window_statistics"]["16"]["partitions"]["train"]["total"]
    prep32 = audit["filtered_window_statistics"]["32"]["partitions"]["train"]["total"]
    lines = [
        "# Rozpoznawanie ćwiczeń z pozy YOLO",
        "",
        f"Test obejmuje odłożone grupy nagrań **{groups}**. "
        f"Okno ma **{length} klatek**, krok **{results['stride']}**, a ziarno wynosi {config['seed']}. "
        f"Funkcja straty jest {'ważona' if results['weighted'] else 'nieważona'}. "
        "Grupa oznacza prefiks nagrania. Tożsamość osób pozostaje nieznana.",
        "",
        "## Audyt i dobór parametrów",
        "",
        f"Przed filtrowaniem jakości dopasowano {audit['raw_window_statistics']['32']['total']['exercise_frames']:,} "
        "klatek ćwiczeń. W 016_fd0hyvd1 poza zakresem pozy pozostały "
        f"{audit['recordings']['016_fd0hyvd1']['labels_without_pose']} etykiety, a 017_j99jnke1 zaczyna się "
        f"od pozy w klatce {audit['recordings']['017_j99jnke1']['pose_frame_range'][0]}. "
        "Etykieta `-1` oznacza klatkę poza ocenianymi ćwiczeniami.",
        "",
        f"AVI pokazuje {video['avi_frames']} klatek z szybkością {video['fps']:g} kl./s. "
        "Indeks filmu 0 odpowiada klatce 1 w CSV. Porównanie z punktami YOLO widocznymi w filmie "
        "wskazuje na płótno współrzędnych 800×600 dla kadru AVI 488×598. "
        f"W klatce {video['first_zero_pair_frame']} punkt RIGHT_EAR ma parę (0, 0), "
        "a znacznik ucha znika w odpowiednim miejscu na sylwetce. Takie pary są maskowane. "
        "Na arkuszu video_audit.jpg widać też klatki po obu stronach wybranych przejść etykiet. "
        "Przejście etykiety może wypaść w środku widocznego już ruchu.",
        "",
        f"Po filtracji pierwsza część treningowa zawiera {prep16['windows']} okien 16-klatkowych "
        f"({pct(prep16['coverage'])} pokrycia) i {prep32['windows']} okien 32-klatkowych "
        f"({pct(prep32['coverage'])} pokrycia). Koder z LSTM osiągnął "
        f"{pct(overfit['accuracy'])} accuracy na próbce {overfit['windows']} okien "
        f"po {overfit['steps']} aktualizacjach.",
        "",
    ]
    lines += table(("Długość", "Macro-F1 walidacji", "Najlepsza epoka"), [
        (size, pct(trial["validation_metrics"]["macro_f1"]), trial["epochs"])
        for size, trial in selection["length_trials"].items()
    ])
    rare = sorted(CLASSES, key=lambda label: coverage["train"]["classes"][str(label)]["windows"])[:3]
    lines += [f"Porównanie ważenia dla {length} klatek obejmuje także trzy klasy o najmniejszej "
              "liczbie okien w pierwszym zbiorze treningowym.", ""]
    lines += table(("Strata", "Macro-F1", *(f"F1 kl. {label}" for label in rare)), [
        ("Zwykła" if name == "unweighted" else "Ważona",
         pct(trial["validation_metrics"]["macro_f1"]),
         *(pct(trial["validation_metrics"]["per_class"][str(label)]["f1"]) for label in rare))
        for name, trial in selection["weight_trials"].items()
    ])
    lines += ["## Pięciokrotna walidacja grupowa", ""]
    lines += table(("Model", "Parametry", "Śr. macro-F1", "Odch. std.", "Wyniki 1–5", "Epoki refit"), [
        (MODEL_NAMES[name], score["parameters"], pct(score["mean"]),
         f"{100 * score['sd']:.2f} p.p.", ", ".join(map(pct, score["folds"])), score["refit_epochs"])
        for name, score in cv["models"].items()
    ])
    lines += table(("Zmiana względem modelu porównawczego", "Średnia [p.p.]", "SD [p.p.]", "Różnice 1–5 [p.p.]"), [
        (f"MLP + LSTM względem {MODEL_NAMES[name]}", f"{100 * score['mean']:+.2f}", f"{100 * score['sd']:.2f}",
         ", ".join(f"{100 * delta:+.2f}" for delta in score["folds"]))
        for name in ("mean_mlp", "pose_lstm") for score in [cv["paired_macro_f1_differences"][f"deep_lstm_minus_{name}"]]
    ])
    lines += ["## Odłożony test na oknach jednorodnych", "",
              "Każde oceniane okno mieści się w jednym ciągłym odcinku ćwiczenia. "
              "Makro-F1 uśrednia wyniki 16 klas. Klasa bez okien i predykcji ma F1 równe 0, "
              "również w zestawieniu pojedynczych nagrań. Okna z jednego nagrania mogą się nakładać.",
              ""]
    lines += table(("Model", "Macro-F1", "Accuracy", "Okna", "Macierz pomyłek"), [
        (MODEL_NAMES[name], pct(score["macro_f1"]), pct(score["accuracy"]), score["windows"],
         f"[PNG](confusion_{name}.png)") for name, score in models.items()
    ])
    deep = models["deep_lstm"]["macro_f1"]
    lines += [
        f"Po zastąpieniu średniej przez LSTM testowe macro-F1 zmieniło się o "
        f"**{100 * (deep - models['mean_mlp']['macro_f1']):+.2f} p.p.** "
        f"Po dodaniu kodera do LSTM zmiana wyniosła **{100 * (deep - models['pose_lstm']['macro_f1']):+.2f} p.p.** "
        f"Klasyfikator częstości wskazywał zawsze klasę {results['majority_class']}.",
        "",
        "### Pokrycie po filtrowaniu",
        "",
    ]
    lines += table(("Podzbiór", "Okna", "Klatki ćwiczeń", "Klatki pokryte", "Pokrycie"), [
        (name, counts["windows"], counts["exercise_frames"], counts["covered_frames"], pct(counts["coverage"]))
        for name in ("train", "validation", "development", "test") for counts in [coverage[name]["total"]]
    ])
    lines += table(("Klasa", "Okna testowe", "Pokrycie testu", *(MODEL_NAMES[name] + " F1" for name in models)), [
        (label, coverage["test"]["classes"][key]["windows"], pct(coverage["test"]["classes"][key]["coverage"]),
         *(pct(scores["per_class"][key]["f1"]) for scores in models.values()))
        for label in CLASSES for key in [str(label)]
    ])
    lines += ["### Wyniki według nagrania", ""]
    lines += table(("Nagranie", "Model", "Okna", "Macro-F1", "Accuracy"), [
        (name, MODEL_NAMES[architecture], score["windows"], pct(score["macro_f1"]), pct(score["accuracy"]))
        for architecture, model in models.items() for name, score in model["per_recording"].items()
    ])
    example = results["error_example"]
    if example:
        row = example["example"]
        lines += ["### Najczęstsze pomyłki MLP + LSTM", ""]
        lines += table(("Etykieta", "Predykcja", "Okna"), [
            (pair["actual"], pair["predicted"], pair["windows"])
            for pair in models["deep_lstm"]["confusion_pairs"]
        ])
        lines += [
            f"W analizowanym oknie {row['recording']}, klatki {row['start_frame']}–{row['end_frame']}, "
            f"model przewidział {example['predicted']} przy etykiecie {example['actual']}. "
            "Rysunek prowadzi ślady nadgarstków i kostek przez pięć kolejnych momentów okna.",
            "",
            "![Przebieg pozy w błędnie rozpoznanym oknie i podobne pozy rozwojowe](confused_motion.png)",
            "",
        ]
        lines += table(("Punkt", "Widoczne kroki", "Średnie przemieszczenie / krok [długość tułowia]"), [
            (item["joint"], item["visible_steps"], f"{item['mean_step']:.3f}" if item["mean_step"] is not None else "—")
            for item in example["joint_motion"]
        ])
        if len(example["references"]) == 2:
            true_ref, predicted_ref = example["references"]
            true_distance, pred_distance = true_ref["rms_pose_distance"], predicted_ref["rms_pose_distance"]
            lines += [
                f"Odległość RMS od najbliższego okna rozwojowego wynosi {true_distance:.3f} dla właściwej klasy "
                f"i {pred_distance:.3f} dla przewidzianej klasy. Odległość obejmuje wspólne widoczne punkty "
                "zestawione w tych samych pozycjach czasowych.",
                "",
            ]
            if pred_distance < true_distance:
                lines += ["W tym oknie sekwencja pozy jest bliższa przykładowi przewidzianej klasy, "
                          "co może wyjaśniać pomyłkę.", ""]
                if all(rise is not None and rise > 0.3
                       for rise in example["wrist_rise"] + predicted_ref["wrist_rise"]):
                    lines += ["W badanym oknie i w najbliższym przykładzie wybranej klasy widać "
                              "obustronne uniesienie nadgarstków. Każdy nadgarstek wznosi się "
                              "względem bioder o ponad 0,3 długości tułowia.", ""]
            else:
                lines += ["W tym oknie najbliższa trajektoria należy do właściwej klasy. "
                          "Odległość pozy wskazuje więc inną klasę niż wyuczona reprezentacja modelu.", ""]
    lines += [
        "## Przebieg ciągły",
        "",
        "Model dostaje bieżące okna pozy w stałym rytmie co osiem klatek. Etykieta CSV "
        "jest dołączana po predykcji. Pokrycie obejmuje w mianowniku wszystkie zaplanowane "
        "klatki decyzyjne, także w trakcie rozgrzewki i przy brakujących pozach. Macro-F1 "
        "liczymy dla decyzji z etykietą ćwiczenia i dostępną predykcją. Gdy okno przecina "
        "początek ćwiczenia, poprawność ocenia klasa klatki końcowej.",
        "",
    ]
    contexts = {"all_exercise": "Ćwiczenia", "interior": "Wnętrze ćwiczenia",
                "crosses_start": "Przecięcie początku", "unknown_history": "Brak wcześniejszej etykiety",
                "background": "Przerwa (−1)"}
    lines += table(("Model", "Kontekst", "Decyzje", "Predykcje", "Pokrycie", "Macro-F1"), [
        (MODEL_NAMES[name], title, row["decision_frames"], row["available_predictions"], pct(row["coverage"]),
         pct(row.get("macro_f1")))
        for name, model in results["continuous"].items() for key, title in contexts.items() for row in [model[key]]
    ])
    lines += [
        "Podczas przerwy lub zmiany ćwiczenia model wybiera jedną z 16 klas, o ile ma pełne okno pozy. "
        "W demonstracji ostatnia predykcja pozostaje widoczna do następnej decyzji lub utraty ciągłości pozy.",
        "",
        "![Przebieg ciągły modelu MLP + LSTM na nagraniach testowych](timeline_deep_lstm.png)",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
