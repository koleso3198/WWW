"""Добавление предоставленной пользователем записи A1 без изменения остальных текстов."""
import json
import shutil

import main


def add():
    source_name = "audio_2026-12-17_18-30-38.ogg"
    clip = "V05-account-A1"
    records = main.read_csv(main.ROOT / "recordings.csv")
    record = next(row for row in records if row["source_file"] == source_name)
    source = main.local_path(record["wav_path"])
    main.wav_info(source)
    plan = main.read_csv(main.ROOT / "plan.csv")
    row = dict(next(row for row in plan if row["card_id"] == clip), speaker_id="UNKNOWN",
               transcript_manual="Не могу вспомнить пароль от рабочей учётной записи. Помогите его сбросить.")
    rows = {row["card_id"]: row for row in main.read_csv(main.ROOT / "dataset.csv")}
    if clip in rows and rows[clip] != row:
        raise ValueError("A1 уже содержит другую разметку; не перезаписываю")
    rows[clip] = row
    if set(rows) != {r["card_id"] for r in plan}:
        raise ValueError("Набор карточек отличается от полного плана")
    target = main.local_path(row["wav_path"])
    if target.exists() and target.read_bytes() != source.read_bytes():
        raise ValueError("A1 WAV уже существует и отличается")
    if not target.exists():
        shutil.copyfile(source, target)
    provenance_path = main.ROOT / "transcript_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance[clip] = {"source_file": source_name, "original_vosk_draft": record["transcript_draft"],
                        "reference_text": row["transcript_manual"], "text_type": "edited_vosk_draft_not_manual",
                        "verified_by_listening": False, "speaker_identity": "unknown",
                        "mapping_confirmed_by_listening": False}
    main.write_json(provenance_path, provenance)
    main.write_csv(main.ROOT / "dataset.csv", main.FIELDS, [rows[r["card_id"]] for r in plan])
    annotations = main.read_csv(main.ROOT / "annotations.csv")
    if not any(r["source_file"] == source_name for r in annotations):
        annotations.append(dict(source_file=source_name, card_id=clip, speaker_id="", transcript_manual="", manual_verified="0"))
        main.write_csv(main.ROOT / "annotations.csv", main.ANNOTATION_FIELDS, annotations)
    mapping = main.read_csv(main.ROOT / "mapping_proposed.csv")
    if not any(r["source_file"] == source_name for r in mapping):
        mapping.append(dict(source_file=source_name, card_id=clip, status="предварительно по ASR, подтвердить на слух",
                            transcript_draft=record["transcript_draft"]))
        main.write_csv(main.ROOT / "mapping_proposed.csv", list(mapping[0]), mapping)
    main.write_json(main.ROOT / "review_data.json", {"recordings": records,
                    "cards": main.read_csv(main.ROOT / "cards.csv"), "annotations": annotations})
    print("A1 добавлена. Теперь 32 WAV, 16 train / 16 test.")


if __name__ == "__main__":
    add()
