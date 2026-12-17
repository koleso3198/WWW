"""Разовое ПРЕДВАРИТЕЛЬНОЕ сопоставление по черновикам; не ручная разметка."""
import main


# Порядок ровно как в recordings.csv (сортировка по имени исходного файла).
CARDS = [
    "V05-network-B1", "V05-network-B2", "V05-network-B3", "V05-network-B4",
    "V05-printer-B1", "V05-printer-B2", "V05-printer-B3", "V05-printer-B4",
    "V05-software-B1", "V05-software-B2", "V05-software-B3", "V05-software-B4",
    "V05-printer-A3", "V05-printer-A4", "V05-software-A1", "V05-software-A2",
    "V05-software-A3", "V05-software-A4", "V05-account-B1", "V05-account-B2",
    "V05-account-B3", "V05-account-B4", "V05-account-A2", "V05-account-A3",
    "V05-account-A4", "V05-network-A1", "V05-network-A2", "V05-network-A3",
    "V05-network-A4", "V05-printer-A1", "V05-printer-A2",
]


def propose():
    records = main.read_csv(main.ROOT / "recordings.csv")
    if len(records) != 31 or records[0]["source_file"] != "audio_2026-12-17_18-11-39.ogg":
        raise ValueError("Исходный набор изменился; прежнее предварительное сопоставление не применимо")
    annotations = main.read_csv(main.ROOT / "annotations.csv")
    if any(row.get("transcript_manual") or row.get("speaker_id") or row.get("manual_verified") == "1"
           or row.get("card_id") for row in annotations):
        raise ValueError("Разметка уже изменена; не перезаписываю")
    proposed = [{"source_file": row["source_file"], "card_id": card,
                 "speaker_id": "", "transcript_manual": "", "manual_verified": "0"}
                for row, card in zip(records, CARDS)]
    main.write_csv(main.ROOT / "annotations.csv", main.ANNOTATION_FIELDS, proposed)
    main.write_csv(main.ROOT / "mapping_proposed.csv",
                   ["source_file", "card_id", "status", "transcript_draft"],
                   [dict(source_file=row["source_file"], card_id=card,
                         status="предварительно по ASR, подтвердить на слух", transcript_draft=row["transcript_draft"])
                    for row, card in zip(records, CARDS)])
    main.write_json(main.ROOT / "review_data.json",
                    {"recordings": records, "cards": main.read_csv(main.ROOT / "cards.csv"), "annotations": proposed})
    print("Предварительные карточки записаны; ручные тексты и дикторы оставлены пустыми.")


if __name__ == "__main__":
    propose()
