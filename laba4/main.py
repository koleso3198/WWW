"""ЛР4, вариант 05: подготовка, строгий аудит и парный эксперимент."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import unicodedata
import wave

ROOT = Path(__file__).resolve().parent
VARIANT = ROOT / "Вариант_05_Техническая_поддержка_офиса"
CLASSES = ["account", "network", "printer", "software"]
FIELDS = ["clip_id", "wav_path", "speaker_id", "card_id", "category", "split", "transcript_manual"]
ANNOTATION_FIELDS = ["source_file", "card_id", "speaker_id", "transcript_manual", "manual_verified"]
PREDICTION_FIELDS = ["clip_id", "category", "transcript_manual", "transcript_asr", "pred_manual", "pred_asr"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path.name}: нет заголовка или есть повторяющиеся столбцы")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{path.name}: число значений не соответствует заголовку")
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def local_path(value: str) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"путь выходит за пределы laba4: {value}")
    return path


def normalize(text: str) -> str:
    # Не удаляем пунктуацию склеиванием слов; Unicode-категории включают тире и кавычки.
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text.lower())
    return " ".join(text.split())


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as wav:
        info = {"channels": wav.getnchannels(), "sample_width": wav.getsampwidth(),
                "sample_rate": wav.getframerate(), "frames": wav.getnframes(),
                "compression": wav.getcomptype()}
        if (info["channels"], info["sample_width"], info["sample_rate"], info["compression"]) != (1, 2, 16000, "NONE"):
            raise ValueError(f"требуется WAV PCM 16 бит / моно / 16000 Гц, получено {info}")
        if info["frames"] <= 0:
            raise ValueError("WAV не содержит кадров")
        # Проверяем фактически доступные данные, а не только заявленный размер.
        actual_bytes = 0
        while block := wav.readframes(8192):
            actual_bytes += len(block)
        if actual_bytes != info["frames"] * 2:
            raise ValueError("обрезанные данные WAV: размер не соответствует заголовку")
        info["duration_seconds"] = round(info["frames"] / 16000, 3)
    return info


def recognize(model, path: Path) -> dict:
    from vosk import KaldiRecognizer

    wav_info(path)
    recognizer = KaldiRecognizer(model, 16000)  # Новый recognizer для каждого WAV.
    recognizer.SetWords(True)
    segments = []
    with wave.open(str(path), "rb") as wav:
        while block := wav.readframes(4000):
            if recognizer.AcceptWaveform(block):
                segments.append(json.loads(recognizer.Result()))
    final = json.loads(recognizer.FinalResult())
    # Пустые сегменты тоже сохраняются в исходном JSON.
    text = " ".join(segment.get("text", "") for segment in [*segments, final]
                    if segment.get("text", ""))
    return {"segments": segments, "final_result": final, "text": text}


def load_model(path: str):
    from vosk import Model, SetLogLevel

    model_path = local_path(path)
    if not all((model_path / folder).is_dir() for folder in ("am", "conf")):
        raise ValueError(f"{model_path}: нет модели Vosk (папок am и conf)")
    SetLogLevel(-1)
    return Model(str(model_path))


def copy_plans() -> None:
    for name in ("plan.csv", "cards.csv"):
        source, target = VARIANT / name, ROOT / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError(f"{name} уже существует и отличается от оригинала; не перезаписываю")
        if not target.exists():
            shutil.copyfile(source, target)


def prepare(args) -> None:
    """Конвертация и черновое ASR для сопоставления; это НЕ ручная разметка."""
    import imageio_ffmpeg

    copy_plans()
    if not (ROOT / "dataset.csv").exists():
        shutil.copyfile(ROOT / "plan.csv", ROOT / "dataset.csv")
    sources = sorted((ROOT / "голосовые").glob("*.ogg"))
    if not sources:
        raise ValueError("В папке голосовые нет OGG")
    model = load_model(args.model)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    records = []
    for source in sources:
        target = ROOT / "recordings" / f"{source.stem}.wav"
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(source),
                            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)], check=True)
        info = wav_info(target)
        raw_path = ROOT / "draft_asr" / f"{source.stem}.json"
        if raw_path.exists() and not args.refresh:
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            raw = recognize(model, target)
            write_json(raw_path, raw)
        records.append({"source_file": source.name, "wav_path": target.relative_to(ROOT).as_posix(),
                        "duration_seconds": info["duration_seconds"], "transcript_draft": raw["text"]})
        print(f"{source.name}: {raw['text']}", flush=True)
    write_csv(ROOT / "recordings.csv", ["source_file", "wav_path", "duration_seconds", "transcript_draft"], records)
    if not (ROOT / "annotations.csv").exists():
        write_csv(ROOT / "annotations.csv", ANNOTATION_FIELDS,
                  [{"source_file": row["source_file"], "card_id": "", "speaker_id": "",
                    "transcript_manual": "", "manual_verified": "0"} for row in records])
    write_json(ROOT / "review_data.json", {"recordings": records, "cards": read_csv(ROOT / "cards.csv"),
                                           "annotations": read_csv(ROOT / "annotations.csv")})
    print(f"Подготовлено {len(records)} записей. Заполните annotations.csv после прослушивания.")


def assemble(args) -> None:
    copy_plans()
    if args.annotations.endswith(".json"):
        annotations = json.loads(local_path(args.annotations).read_text(encoding="utf-8"))
    else:
        annotations = read_csv(local_path(args.annotations))
    plan = read_csv(ROOT / "plan.csv")
    planned = {row["card_id"]: row for row in plan}
    seen_cards, seen_sources = set(), set()
    errors = []
    valid = {}
    for number, annotation in enumerate(annotations, 2):
        prefix = f"разметка, строка {number}"
        card = annotation.get("card_id", "").strip()
        source_name = annotation.get("source_file", "")
        if not card:
            errors.append(f"{prefix}: не выбрана карточка ({source_name})")
            continue
        if card not in planned:
            errors.append(f"{prefix}: неизвестная карточка {card}")
            continue
        if card in seen_cards or source_name in seen_sources:
            errors.append(f"{prefix}: повтор карточки или исходного файла")
            continue
        seen_cards.add(card)
        seen_sources.add(source_name)
        if Path(source_name).name != source_name:
            errors.append(f"{prefix}: source_file должен быть именем файла")
            continue
        source = ROOT / "recordings" / f"{Path(source_name).stem}.wav"
        try:
            wav_info(source)
        except (ValueError, OSError, EOFError, wave.Error) as exc:
            errors.append(f"{prefix}, {source.name}: {exc}")
            continue
        speaker = annotation.get("speaker_id", "").strip()
        transcript = annotation.get("transcript_manual", "").strip()
        if not re.fullmatch(r"S\d{2,}", speaker):
            errors.append(f"{prefix}: укажите подтверждённого диктора, например S01")
            continue
        if not transcript or str(annotation.get("manual_verified", "0")) != "1":
            errors.append(f"{prefix}: нет ручного текста, проверенного на слух (manual_verified=1)")
            continue
        row = dict(planned[card], speaker_id=speaker, transcript_manual=transcript)
        valid[card] = (row, source)
    errors.extend(f"не размечена карточка {card}" for card in planned if card not in valid)
    if errors:
        write_json(ROOT / "assembly_errors.json", errors)
        raise ValueError("Сборка остановлена, dataset/audio не изменены:\n" + "\n".join(errors))
    # Проверяем ВСЁ до копирования, чтобы неполная разметка не стала готовым датасетом.
    for row, source in valid.values():
        target = local_path(row["wav_path"])
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError(f"{row['wav_path']}: уже существует другой WAV; не перезаписываю")
    rows = []
    for planned_row in plan:
        row, source = valid[planned_row["card_id"]]
        target = local_path(row["wav_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        rows.append(row)
    write_csv(ROOT / "dataset.csv", FIELDS, rows)
    write_csv(ROOT / "annotations.csv", ANNOTATION_FIELDS,
              [{field: row.get(field, "") for field in ANNOTATION_FIELDS} for row in annotations])
    print("Собран dataset.csv и 32 WAV в audio/.")


def audit_data() -> dict:
    errors, warnings = [], []
    result = {"ok": False, "errors": errors, "warnings": warnings,
              "class_counts": {}, "speaker_counts": {}, "wav_info": {}}
    tables = {}
    for name in ("plan.csv", "cards.csv", "dataset.csv"):
        try:
            tables[name] = read_csv(ROOT / name)
        except (ValueError, OSError) as exc:
            errors.append(f"{name}: {exc}")
    if len(tables) != 3:
        return result
    plan, cards, data = (tables[name] for name in ("plan.csv", "cards.csv", "dataset.csv"))
    for name, rows, required in (("plan.csv", plan, FIELDS), ("dataset.csv", data, FIELDS),
                                 ("cards.csv", cards, ["card_id", "category", "split", "scenario", "category_name"])):
        if len(rows) != 32:
            errors.append(f"{name}: требуется 32 строки, получено {len(rows)}")
        if any(set(required) - row.keys() for row in rows):
            errors.append(f"{name}: отсутствуют обязательные столбцы")
            return result
        for field in (["card_id"] if name == "cards.csv" else ["clip_id", "wav_path", "card_id"]):
            counts = Counter(row[field] for row in rows)
            for value, count in counts.items():
                if not value or count > 1:
                    errors.append(f"{name}: {field}={value!r}, встречается {count} раз")
    # Сверяем комплект с исходным вариантом, не доверяем совместно изменённым таблицам.
    for name in ("plan.csv", "cards.csv"):
        if tables[name] != read_csv(VARIANT / name):
            errors.append(f"{name}: отличается от исходного файла варианта 05")
    by_plan = {row["clip_id"]: row for row in plan}
    by_card = {row["card_id"]: row for row in cards}
    if set(row["clip_id"] for row in data) != set(by_plan):
        errors.append("dataset.csv: набор clip_id не совпадает с plan.csv")
    counts, speakers = Counter(), Counter()
    split_cards = {"train": set(), "test": set()}
    split_speakers = {"train": set(), "test": set()}
    for number, row in enumerate(data, 2):
        prefix = f"dataset.csv, строка {number}, {row['clip_id']}"
        planned = by_plan.get(row["clip_id"])
        if planned:
            for field in ("clip_id", "wav_path", "card_id", "category", "split"):
                if row[field] != planned[field]:
                    errors.append(f"{prefix}: {field} не совпадает с plan.csv")
        card = by_card.get(row["card_id"])
        if not card:
            errors.append(f"{prefix}: неизвестная карточка")
        elif any(row[field] != card[field] for field in ("category", "split")):
            errors.append(f"{prefix}: категория/split не совпадают с cards.csv")
        if row["category"] not in CLASSES or row["split"] not in split_cards:
            errors.append(f"{prefix}: неизвестная категория или split")
        else:
            counts[row["split"], row["category"]] += 1
            speakers[row["speaker_id"], row["split"]] += 1
            split_cards[row["split"]].add(row["card_id"])
            if row["speaker_id"].strip():
                split_speakers[row["split"]].add(row["speaker_id"])
        if not re.fullmatch(r"S\d{2,}", row["speaker_id"]):
            errors.append(f"{prefix}: не заполнен/некорректен speaker_id")
        if not row["transcript_manual"].strip():
            errors.append(f"{prefix}: пуста transcript_manual")
        elif not normalize(row["transcript_manual"]):
            errors.append(f"{prefix}: расшифровка содержит только пунктуацию")
        if re.search(r"\d", row["transcript_manual"]):
            errors.append(f"{prefix}: числа в ручной расшифровке должны быть написаны словами")
        try:
            path = local_path(row["wav_path"])
            if not path.is_relative_to(ROOT / "audio") or path.suffix.lower() != ".wav":
                raise ValueError("WAV должен лежать в audio/")
            info = wav_info(path)
            result["wav_info"][row["clip_id"]] = info
            if not 5 <= info["duration_seconds"] <= 20:
                warnings.append(f"{row['wav_path']}: длительность {info['duration_seconds']} с вне ориентира 5–20 с")
        except (OSError, ValueError, EOFError, wave.Error) as exc:
            errors.append(f"{prefix}, {row['wav_path']}: {exc}")
    for split in ("train", "test"):
        result["class_counts"][split] = {category: counts[split, category] for category in CLASSES}
        for category in CLASSES:
            if counts[split, category] != 4:
                errors.append(f"{split}/{category}: требуется 4 записи, получено {counts[split, category]}")
    common = sorted(split_cards["train"] & split_cards["test"])
    if common:
        errors.append(f"карточки в обеих частях: {common}")
    result["common_cards"] = common
    result["speaker_counts"] = {speaker: {split: speakers[speaker, split] for split in ("train", "test")}
                                for speaker in sorted({row["speaker_id"] for row in data} - {""})}
    result["test_speakers_seen_in_train"] = sorted(split_speakers["test"] & split_speakers["train"])
    result["new_test_speakers"] = sorted(split_speakers["test"] - split_speakers["train"])
    result["ok"] = not errors
    return result


def audit(args) -> None:
    result = audit_data()
    write_json(ROOT / "audit.json", result)
    for split, counts in result["class_counts"].items():
        print(split, counts)
    for error in result["errors"]:
        print("ОШИБКА:", error)
    for warning in result["warnings"]:
        print("ПРЕДУПРЕЖДЕНИЕ:", warning)
    if not result["ok"]:
        raise ValueError("Аудит не пройден. Подробности: audit.json")
    print("Аудит пройден.")


def matrix_csv(name: str, matrix) -> None:
    write_csv(ROOT / name, ["true_category", *CLASSES],
              [dict(true_category=category, **dict(zip(CLASSES, map(int, matrix[index]))))
               for index, category in enumerate(CLASSES)])


def error_pairs(rows: list[dict], prediction: str) -> str:
    counts = Counter((row["category"], row[prediction]) for row in rows if row["category"] != row[prediction])
    return "; ".join(f"{true} → {pred}: {count}" for (true, pred), count in counts.most_common()) or "нет ошибок"


def explain_features(pipeline, text: str, predicted: str) -> str:
    vectorizer, classifier = pipeline.named_steps["tfidf"], pipeline.named_steps["classifier"]
    vector = vectorizer.transform([normalize(text)])
    names = vectorizer.get_feature_names_out()
    index = list(classifier.classes_).index(predicted)
    contributions = [(names[column], float(value * classifier.coef_[index, column]))
                     for column, value in zip(vector.indices, vector.data)]
    positive = sorted((item for item in contributions if item[1] > 0), key=lambda item: -item[1])[:5]
    return ", ".join(f"{word} ({weight:+.3f})" for word, weight in positive) or "нет положительных текстовых признаков; решение по смещениям/остальным весам"


def run(args) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.pipeline import Pipeline

    result = audit_data()
    write_json(ROOT / "audit.json", result)
    provisional = getattr(args, "allow_incomplete", False)
    if provisional:
        permitted = (
            r"dataset\.csv: требуется 32 строки, получено 31",
            r"dataset\.csv: набор clip_id не совпадает с plan\.csv",
            r"dataset\.csv, строка \d+, V05-[\w-]+: не заполнен/некорректен speaker_id",
            r"train/account: требуется 4 записи, получено 3",
        )
        blocking = [error for error in result["errors"] if not any(re.fullmatch(pattern, error) for pattern in permitted)]
        provenance_path = ROOT / "transcript_provenance.json"
        if not provenance_path.exists():
            raise ValueError("Для предварительного запуска требуется transcript_provenance.json")
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        provisional_data = read_csv(ROOT / "dataset.csv")
        full_expected = {row["clip_id"] for row in read_csv(ROOT / "plan.csv")}
        expected = full_expected if len(provisional_data) == 32 else full_expected - {"V05-account-A1"}
        if len(provisional_data) not in (31, 32) or {row["clip_id"] for row in provisional_data} != expected:
            blocking.append("Предварительный режим разрешён для полного набора или 31 карточки без V05-account-A1")
        if any(row["speaker_id"] != "UNKNOWN" for row in provisional_data):
            blocking.append("В этом предварительном режиме дикторы должны быть обозначены UNKNOWN")
        if set(provenance) != expected or any(item.get("verified_by_listening") is not False for item in provenance.values()):
            blocking.append("Некорректное происхождение предварительных текстов")
        if blocking:
            raise ValueError("Неустранимые ошибки:\n" + "\n".join(blocking))
    if not result["ok"] and not provisional:
        raise ValueError("Эксперимент запрещён до успешного аудита: см. audit.json")
    data = read_csv(ROOT / "dataset.csv")
    train = [row for row in data if row["split"] == "train"]
    test = [row for row in data if row["split"] == "test"]
    # Настройки фиксированы заранее; test не используется для подбора параметров.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=1.0,
                                 sublinear_tf=True, lowercase=False, token_pattern=r"(?u)\b\w\w+\b")),
        ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)),
    ])
    pipeline.fit([normalize(row["transcript_manual"]) for row in train], [row["category"] for row in train])
    model = load_model(args.model)
    rows = []
    for row in test:
        raw = recognize(model, local_path(row["wav_path"]))
        write_json(ROOT / "asr_raw" / f"{row['clip_id']}.json", raw)
        rows.append({"clip_id": row["clip_id"], "category": row["category"],
                     "transcript_manual": row["transcript_manual"], "transcript_asr": raw["text"]})
    # Пустые ASR не заменяются и не исключаются: transform("") даёт нулевой вектор.
    manual_predictions = pipeline.predict([normalize(row["transcript_manual"]) for row in rows])
    asr_predictions = pipeline.predict([normalize(row["transcript_asr"]) for row in rows])
    for row, manual, asr in zip(rows, manual_predictions, asr_predictions):
        row.update(pred_manual=str(manual), pred_asr=str(asr))
    truth = [row["category"] for row in rows]
    manual_f1 = float(f1_score(truth, manual_predictions, labels=CLASSES, average="macro", zero_division=0))
    asr_f1 = float(f1_score(truth, asr_predictions, labels=CLASSES, average="macro", zero_division=0))
    changed = [row for row in rows if row["pred_manual"] != row["pred_asr"]]
    empty = sum(not row["transcript_asr"].strip() for row in rows)
    manual_matrix = confusion_matrix(truth, manual_predictions, labels=CLASSES)
    asr_matrix = confusion_matrix(truth, asr_predictions, labels=CLASSES)
    write_csv(ROOT / "predictions.csv", PREDICTION_FIELDS, rows)
    matrix_csv("confusion_manual.csv", manual_matrix)
    matrix_csv("confusion_asr.csv", asr_matrix)
    versions = {name: importlib.metadata.version(name) for name in ("vosk", "scikit-learn", "numpy", "scipy")}
    metrics = {"macro_f1_manual": manual_f1, "macro_f1_asr": asr_f1,
               "delta_asr_minus_manual": asr_f1 - manual_f1, "changed_predictions": len(changed),
               "empty_asr": empty, "class_order": CLASSES, "versions": versions,
               "python": platform.python_version(), "model": args.model}
    metrics.update(provisional=provisional, train_count=len(train), test_count=len(test),
                   reference_text_type="edited_vosk_draft_not_manual" if provisional else "manual",
                   strict_audit_passed=result["ok"])
    write_json(ROOT / "metrics.json", metrics)
    priority = sorted(enumerate(rows), key=lambda pair: (
        pair[1]["pred_manual"] == pair[1]["pred_asr"],
        not (pair[1]["pred_manual"] != pair[1]["pred_asr"] or
             pair[1]["pred_manual"] != pair[1]["category"] or pair[1]["pred_asr"] != pair[1]["category"]), pair[0]))
    lines = ["ЛР № 4. Голосовая диспетчерская", f"Группа и участники: {args.team}",
             "Номер и название варианта: 05. Техническая поддержка офиса", "", "1. Данные",
             f"WAV: train={len(train)}, test={len(test)}, всего={len(data)}.", "Категория | train | test"]
    lines += [f"{category} | {result['class_counts']['train'][category]} | {result['class_counts']['test'][category]}"
              for category in CLASSES]
    lines += [f"Число дикторов: {len(result['speaker_counts'])}", "Диктор | train | test"]
    lines += [f"{speaker} | {counts['train']} | {counts['test']}" for speaker, counts in result["speaker_counts"].items()]
    lines += ["Аудит пройден: все WAV существуют, PCM 16 бит, моно, 16000 Гц, данные не обрезаны.",
              "Разметка заполнена, clip_id/wav_path/card_id уникальны; plan/cards сверены с оригиналами.",
              "В каждом классе четыре train и четыре test; общих карточек нет.",
              "Структурная проверка не доказывает дословность текста или отсутствие обрезанных слов: нужна проверка на слух."]
    lines += result["warnings"]
    lines += ["", "2. Метод", f"Python {platform.python_version()}; пакеты: {versions}.",
              f"Локальная модель: {args.model}.",
              "Нормализация: нижний регистр, Unicode-пунктуация заменена пробелами, лишние пробелы убраны.",
              "TF-IDF: word, ngram_range=(1,2), min_df=1, max_df=1.0, sublinear_tf=True, norm=l2; слова длиной от двух символов.",
              "LogisticRegression: C=1.0, solver=lbfgs, max_iter=1000, random_state=42, прочие настройки по умолчанию.",
              "TF-IDF и классификатор обучены только на 16 ручных текстах train. Вход — только текст.",
              "Параметры заданы до test. Одна модель, одинаковые 16 тестовых записей в обоих прогонах.",
              "Для каждого WAV новый recognizer; объединены завершённые сегменты и FinalResult в порядке произнесения.",
              "Исходные результаты (включая пустые) сохранены в asr_raw/. Черновики draft_asr/ не используются как ручные тексты.",
              "", "3. Результаты на одних и тех же 16 клипах",
              f"Macro-F1 для ручного текста: {manual_f1:.6f}", f"Macro-F1 для автоматического текста: {asr_f1:.6f}",
              f"Разница (автоматический минус ручной): {asr_f1 - manual_f1:+.6f}",
              f"Число записей со сменой категории: {len(changed)}", f"Число пустых автоматических расшифровок: {empty}",
              "Macro-F1 вычислен по всем четырём классам, zero_division=0.",
              "Матрицы: confusion_manual.csv, confusion_asr.csv; строки — истинные классы, столбцы — предсказания.",
              "Общий порядок: " + ", ".join(CLASSES), "Ручной текст:"]
    lines += [f"{category}: {list(map(int, manual_matrix[index]))}" for index, category in enumerate(CLASSES)]
    lines += ["ASR:"]
    lines += [f"{category}: {list(map(int, asr_matrix[index]))}" for index, category in enumerate(CLASSES)]
    lines += ["Ошибки ручного текста: " + error_pairs(rows, "pred_manual"),
              "Ошибки ASR: " + error_pairs(rows, "pred_asr"), "", "4. Разбор трёх клипов"]
    for _, row in priority[:3]:
        lines += [f"\n{row['clip_id']}; истинный класс: {row['category']}",
                  f"Ручной текст: {row['transcript_manual']}", f"ASR: {row['transcript_asr'] or '[пустая строка]'}",
                  f"Предсказания: ручной={row['pred_manual']}; ASR={row['pred_asr']}",
                  "Положительные вклады TF-IDF×вес в ручное решение: " + explain_features(pipeline, row["transcript_manual"], row["pred_manual"]),
                  "Положительные вклады TF-IDF×вес в ASR-решение: " + explain_features(pipeline, row["transcript_asr"], row["pred_asr"])]
        if row["pred_manual"] == row["category"] and row["pred_asr"] != row["category"]:
            lines.append("Ошибка появилась после распознавания; изменение текста изменило решение той же модели.")
        elif row["pred_manual"] != row["category"]:
            lines.append("Ошибка присутствовала уже на ручном тексте: её нельзя объяснять только распознаванием.")
        else:
            lines.append("Решение корректно в обоих прогонах, несмотря на различия текстов.")
    introduced = [r["clip_id"] for r in rows if r["pred_manual"] == r["category"] and r["pred_asr"] != r["category"]]
    fixed = [r["clip_id"] for r in rows if r["pred_manual"] != r["category"] and r["pred_asr"] == r["category"]]
    manual_errors = [r["clip_id"] for r in rows if r["pred_manual"] != r["category"]]
    lines += ["", "5. Вывод", "Сменили предсказание: " + (", ".join(r["clip_id"] for r in changed) or "нет"),
              "Ошибки уже на ручном тексте: " + (", ".join(manual_errors) or "нет"),
              "Новые ошибки после ASR: " + (", ".join(introduced) or "нет"),
              "Ошибки ручного прогона, исчезнувшие после ASR: " + (", ".join(fixed) or "нет"),
              "При малом train (16 текстов) ограничен словарь и разнообразие формулировок; ошибки на ручном тексте относятся к классификации.",
              "Разность F1 описывает влияние ASR на этой выборке, но не является оценкой точности распознавания речи.",
              "Голоса test, представленные в train: " + (", ".join(result["test_speakers_seen_in_train"]) or "нет"),
              "Новые голоса test: " + (", ".join(result["new_test_speakers"]) or "нет")]
    if not result["new_test_speakers"]:
        lines.append("Все голоса test встречались в train. По этому эксперименту нельзя судить о качестве на новых голосах.")
    else:
        lines.append("В test есть новые голоса, но малая выборка не позволяет уверенно обобщать качество на всех новых дикторов.")
    if provisional:
        full_dataset = len(data) == 32
        # Не оставляем утверждения полного режима в отчёте о неполных данных.
        replacements = {
            "Число дикторов: 1": "Число дикторов: неизвестно; UNKNOWN — заглушка, не один реальный человек.",
            "Аудит пройден: все WAV существуют, PCM 16 бит, моно, 16000 Гц, данные не обрезаны.":
                f"Строгий аудит НЕ пройден из-за UNKNOWN. Все {len(data)} имеющихся WAV существуют и соответствуют формату PCM 16 бит, моно, 16000 Гц.",
            "В каждом классе четыре train и четыре test; общих карточек нет.":
                "В каждом классе четыре train и четыре test; общих карточек нет." if full_dataset else
                "В train/account три записи; в остальных группах по четыре. Общих карточек train/test нет.",
            "TF-IDF и классификатор обучены только на 16 ручных текстах train. Вход — только текст.":
                f"TF-IDF и классификатор обучены только на {len(train)} отредактированных черновиках Vosk train. Вход — только текст.",
            "Исходные результаты (включая пустые) сохранены в asr_raw/. Черновики draft_asr/ не используются как ручные тексты.":
                "Референсные тексты подготовлены редактированием результатов Vosk; сравнение выполнено с исходными результатами распознавания. Исходные ASR test сохранены в asr_raw/.",
            "Все голоса test встречались в train. По этому эксперименту нельзя судить о качестве на новых голосах.":
                "Распределение дикторов неизвестно. По UNKNOWN нельзя установить пересечение реальных голосов train/test.",
            "Голоса test, представленные в train: UNKNOWN": "Пересечение реальных дикторов train/test: не установлено.",
            "Новые голоса test: нет": "Наличие новых реальных дикторов в test: неизвестно.",
            "При малом train (16 текстов) ограничен словарь и разнообразие формулировок; ошибки на ручном тексте относятся к классификации.":
                f"При малом train ({len(train)} текстов) ограничен словарь и разнообразие формулировок; ошибки на референсном тексте относятся к классификации и возможным ошибкам его редакции.",
        }
        lines = [replacements.get(line, line).replace("Ручной текст", "Референсный текст")
                 .replace("ручного текста", "референсного текста")
                 .replace("для ручного текста", "для референсного текста")
                 .replace("ручном тексте", "референсном тексте")
                 .replace("ручное решение", "референсное решение")
                 .replace("ручного прогона", "референсного прогона")
                 .replace("ручной=", "референс=")
                 .replace("автоматический минус ручной", "автоматический минус референсный") for line in lines]
        lines = [line for line in lines if not line.startswith("Структурная проверка не доказывает")]
        lines = ["СРАВНЕНИЕ РЕФЕРЕНСНЫХ ТЕКСТОВ И РАСПОЗНАВАНИЯ VOSK",
                 ("Набор полный: 32 записи; дикторы не установлены (UNKNOWN)." if full_dataset else
                  "По просьбе пользователя отсутствующая V05-account-A1 исключена; дикторы не установлены (UNKNOWN)."),
                 ("Полный план сохранён неизменным (32 карточки), dataset содержит 32. Все 16 train и 16 test использованы." if full_dataset else
                  "Полный план сохранён неизменным (32 карточки), dataset содержит 31. Пропуск в train, все 16 test использованы."), "", *lines,
                 "", "Ошибки строгого аудита:", *result["errors"]]
    (ROOT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "assemble", "audit", "run"))
    parser.add_argument("--model", default="models/vosk-model-small-ru-0.22")
    parser.add_argument("--annotations", default="annotations.csv")
    parser.add_argument("--refresh", action="store_true", help="заново распознать черновики")
    parser.add_argument("--allow-incomplete", action="store_true", help="предварительный запуск 31/32 записей с UNKNOWN и редакторскими черновиками")
    parser.add_argument("--team", default="не указаны — заполнить перед сдачей")
    args = parser.parse_args()
    try:
        {"prepare": prepare, "assemble": assemble, "audit": audit, "run": run}[args.command](args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
