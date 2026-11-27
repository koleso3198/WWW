#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Воспроизводимый конвейер ЛР3, вариант 05 — NOIZEUS street."""
#Этап 1. Подготовка данных и аудит датасета
from __future__ import annotations
import argparse
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

SNR_LEVELS = (0, 5, 10, 15)
NOISE = "street"
PHRASE_RE = re.compile(r"(sp\d{2})", re.IGNORECASE)
FILTER_ORDER = 4
CUTOFF_HZ = 250.0


def phrase_id(path: Path) -> str | None:
    m = PHRASE_RE.search(path.stem)
    return m.group(1).lower() if m else None


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else float("nan")


def peak_dbfs(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return float(20 * np.log10(max(peak, 1e-15)))


def bit_depth(subtype: str) -> str:
    # soundfile reports PCM_16, PCM_24, PCM_32, FLOAT, DOUBLE, etc.
    m = re.search(r"(\d+)", subtype or "")
    return f"{m.group(1)} бит" if m else (subtype or "не определена")


def load_audio(path: Path):
    info = sf.info(str(path))
    data, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return data, sr, info


def inventory(dataset: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(dataset.rglob("*.wav")):
        try:
            x, sr, info = load_audio(path)
            rel = path.relative_to(dataset).as_posix()
            is_clean = rel.startswith("clean/")
            rows.append({
                "file": path.name, "relative_path": rel,
                "record_type": "clean" if is_clean else "noisy",
                "noise_type": "—" if is_clean else NOISE,
                "nominal_snr_db": np.nan if is_clean else next(
                    (v for v in SNR_LEVELS if f"{v}db" in rel.lower()), np.nan),
                "phrase_id": phrase_id(path), "duration_s": len(x) / sr,
                "sample_rate_hz": sr, "channels": x.shape[1],
                "bit_depth_or_subtype": bit_depth(info.subtype),
                "subtype": info.subtype, "min_amplitude": float(np.min(x)),
                "max_amplitude": float(np.max(x)), "peak_dbfs": peak_dbfs(x),
                "rms": rms(x), "frames": len(x), "status": "OK"
            })
        except Exception as exc:
            rows.append({"file": path.name,
                         "relative_path": path.relative_to(dataset).as_posix(),
                         "record_type": "unknown", "phrase_id": phrase_id(path),
                         "status": f"ERROR: {exc}"})
    return pd.DataFrame(rows)

#Этап 2. Математическое ядро и цифровая обработка сигналов (DSP)
def locate_clean(dataset: Path, pid: str) -> Path | None:
    matches = [p for p in (dataset / "clean").glob("*.wav")
               if phrase_id(p) == pid.lower()]
    return matches[0] if len(matches) == 1 else None


def locate_noisy(dataset: Path, pid: str, level: int) -> Path | None:
    folder = dataset / "noisy" / NOISE / f"{level}dB"
    matches = [p for p in folder.glob("*.wav") if phrase_id(p) == pid.lower()]
    return matches[0] if len(matches) == 1 else None


def aligned_pair(clean_path: Path, test_path: Path):
    clean, sr_c, _ = load_audio(clean_path)
    test, sr_t, _ = load_audio(test_path)
    if sr_c != sr_t:
        raise ValueError(f"разные sample rate: clean={sr_c}, test={sr_t}")
    if clean.shape[1] != test.shape[1]:
        raise ValueError(f"разное число каналов: clean={clean.shape[1]}, test={test.shape[1]}")
    if clean.shape[0] != test.shape[0]:
        raise ValueError(f"разное число отсчётов: clean={len(clean)}, test={len(test)}")
    return clean, test, sr_c


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    err = reference - estimate
    numerator = float(np.sum(reference ** 2))
    denominator = float(np.sum(err ** 2))
    if denominator <= 1e-30:
        return float("inf")
    if numerator <= 1e-30:
        return float("-inf")
    return float(10.0 * np.log10(numerator / denominator))


def filter_audio(x: np.ndarray, sr: int):
    if CUTOFF_HZ >= sr / 2:
        raise ValueError(f"частота Найквиста {sr/2:g} Гц ниже/равна частоте среза")
    sos = signal.butter(FILTER_ORDER, CUTOFF_HZ, btype="highpass",
                        fs=sr, output="sos")
    # Для очень коротких записей filtfilt может быть невозможен.
    y = signal.sosfiltfilt(sos, x, axis=0)
    return y, sos


def write_wav(path: Path, x: np.ndarray, sr: int, subtype: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Сохранить исходный subtype, если он поддерживается soundfile.
    try:
        sf.write(str(path), x, sr, subtype=subtype)
    except Exception:
        sf.write(str(path), x, sr, subtype="PCM_16")

#Этап 3. Спектральный анализ и визуализация
def amplitude_spectrum(x: np.ndarray, sr: int):
    mono = np.mean(x, axis=1)
    n = len(mono)
    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(mono * window))
    freq = np.fft.rfftfreq(n, 1 / sr)
    spec_db = 20 * np.log10(np.maximum(spec / max(np.sum(window), 1e-15), 1e-12))
    return freq, spec_db


def plot_phrase(pid: str, clean_path: Path, noisy_paths: dict[int, Path],
                processed_paths: dict[int, Path], plot_dir: Path):
    clean, sr, _ = load_audio(clean_path)
    clean_m = np.mean(clean, axis=1)
    signals = {"clean": clean}
    for level, path in noisy_paths.items():
        signals[f"noisy_{level}dB"] = load_audio(path)[0]
    for level, path in processed_paths.items():
        signals[f"filtered_{level}dB"] = load_audio(path)[0]

    # Waveform: clean + четыре noisy, общая шкала времени и амплитуды.
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True, sharey=True)
    selected = [("clean", clean)] + [(f"noisy_{v}dB", signals[f"noisy_{v}dB"]) for v in SNR_LEVELS]
    max_seconds = min(len(clean) / sr, 4.0)
    for ax, (label, arr) in zip(axes, selected):
        mono = np.mean(arr, axis=1)
        n = min(len(mono), int(max_seconds * sr))
        t = np.arange(n) / sr
        ax.plot(t, mono[:n], linewidth=0.55)
        ax.set_ylabel("Амплитуда")
        ax.set_title(label)
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Время, с")
    fig.suptitle(f"{pid}: временные формы (общая шкала)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{pid}_waveform.png", dpi=160)
    plt.close(fig)

    # FFT clean + noisy + filtered; одна общая шкала частот и dB.
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, arr in selected:
        f, db = amplitude_spectrum(arr, sr)
        ax.plot(f, db, label=label, linewidth=0.85)
    ax.set_xlim(0, sr / 2)
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Амплитуда спектра, дБ")
    ax.set_title(f"{pid}: FFT clean и noisy")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{pid}_fft.png", dpi=160)
    plt.close(fig)

    # Спектрограммы: clean и 4 noisy, одинаковый диапазон dB.
    specs = []
    for label, arr in selected:
        mono = np.mean(arr, axis=1)
        f, t, z = signal.stft(mono, sr, nperseg=256, noverlap=192)
        db = 20 * np.log10(np.maximum(np.abs(z), 1e-8))
        specs.append((label, f, t, db))
    vmin = min(float(np.percentile(s[3], 5)) for s in specs)
    vmax = max(float(np.percentile(s[3], 99)) for s in specs)
    fig, axes = plt.subplots(5, 1, figsize=(12, 12), sharex=True, sharey=True)
    for ax, (label, f, t, db) in zip(axes, specs):
        im = ax.pcolormesh(t, f, db, shading="auto", vmin=vmin, vmax=vmax)
        ax.set_ylim(0, sr / 2)
        ax.set_ylabel("Частота, Гц")
        ax.set_title(label)
    axes[-1].set_xlabel("Время, с")
    fig.colorbar(im, ax=axes, label="Уровень, дБ")
    fig.suptitle(f"{pid}: спектрограммы (общая цветовая шкала)")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{pid}_spectrogram.png", dpi=160)
    plt.close(fig)

    # Дополнительное сравнение фильтрации для 4 условий.
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for ax, level in zip(axes, SNR_LEVELS):
        for label, arr in [(f"noisy {level} dB", signals[f"noisy_{level}dB"]),
                           (f"filtered {level} dB", signals[f"filtered_{level}dB"])]:
            f, db = amplitude_spectrum(arr, sr)
            ax.plot(f, db, label=label, linewidth=0.85)
        ax.set_xlim(0, sr / 2)
        ax.set_ylabel("дБ")
        ax.set_title(f"SNR nominal {level} dB")
        ax.grid(True, alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("Частота, Гц")
    fig.suptitle(f"{pid}: спектр до и после фильтрации")
    fig.tight_layout()
    fig.savefig(plot_dir / f"{pid}_filter_comparison.png", dpi=160)
    plt.close(fig)

#Этап 4. Оркестрация конвейера, эксперимент и генерация отчёта
def main():
    parser = argparse.ArgumentParser(description="ЛР3, вариант 05 — анализ NOIZEUS street")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--phrases", nargs=3, default=["sp01", "sp02", "sp03"])
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    out = args.out.resolve()
    plots = out / "plots"
    processed = out / "processed"
    plots.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    if not (dataset / "clean").is_dir() or not (dataset / "noisy" / NOISE).is_dir():
        sys.exit("Не найдена структура dataset/clean и dataset/noisy/street. Сначала запустите download_dataset.py.")

    inv = inventory(dataset)
    inv.to_csv(out / "file_inventory.csv", index=False, encoding="utf-8-sig")

    pair_rows = []
    for level in SNR_LEVELS:
        for pid_num in range(1, 31):
            pid = f"sp{pid_num:02d}"
            cp, npth = locate_clean(dataset, pid), locate_noisy(dataset, pid, level)
            pair_rows.append({"phrase_id": pid, "nominal_snr_db": level,
                              "clean_found": cp is not None, "noisy_found": npth is not None,
                              "pair_complete": cp is not None and npth is not None})
    pairing = pd.DataFrame(pair_rows)
    pairing.to_csv(out / "pairing_check.csv", index=False, encoding="utf-8-sig")

    # Измерить метрику для всех 120 пар.
    all_snr = []
    for row in pair_rows:
        if not row["pair_complete"]:
            continue
        cp = locate_clean(dataset, row["phrase_id"])
        npth = locate_noisy(dataset, row["phrase_id"], row["nominal_snr_db"])
        try:
            c, n, sr = aligned_pair(cp, npth)
            all_snr.append({"phrase_id": row["phrase_id"], "nominal_snr_db": row["nominal_snr_db"],
                            "measured_snr_db": snr_db(c, n), "sample_rate_hz": sr,
                            "frames": len(c), "status": "OK"})
        except Exception as exc:
            all_snr.append({"phrase_id": row["phrase_id"], "nominal_snr_db": row["nominal_snr_db"],
                            "measured_snr_db": np.nan, "status": f"SKIPPED: {exc}"})
    all_snr_df = pd.DataFrame(all_snr)
    all_snr_df.to_csv(out / "measured_snr_all.csv", index=False, encoding="utf-8-sig")

    # Выбранные три фразы: 12 WAV, фильтрация, сравнение до/после.
    experiment_rows = []
    for raw_pid in args.phrases:
        pid = raw_pid.lower()
        if not re.fullmatch(r"sp\d{2}", pid):
            raise ValueError(f"Неверный ID фразы: {raw_pid}")
        cp = locate_clean(dataset, pid)
        if cp is None:
            print(f"[WARN] Для {pid} не найден единственный clean WAV; фраза пропущена.")
            continue
        noisy_paths, processed_paths = {}, {}
        for level in SNR_LEVELS:
            npth = locate_noisy(dataset, pid, level)
            if npth is None:
                print(f"[WARN] Для {pid}, {level} dB не найден noisy WAV.")
                continue
            try:
                clean, noisy, sr = aligned_pair(cp, npth)
                filtered, _ = filter_audio(noisy, sr)
                # Сохраняем обработанный WAV с исходной частотой дискретизации.
                _, _, source_info = load_audio(npth)
                output_path = processed / f"{pid}_street_{level}dB_highpass250Hz.wav"
                write_wav(output_path, filtered, sr, source_info.subtype)
                noisy_paths[level] = npth
                processed_paths[level] = output_path

                before = snr_db(clean, noisy)
                after = snr_db(clean, filtered)
                delta = after - before
                clipped = bool(np.any(np.abs(filtered) >= 1.0))
                comment = ("улучшение по SNR" if delta > 0.05 else
                           "ухудшение по SNR" if delta < -0.05 else "изменение близко к нулю")
                experiment_rows.extend([
                    {"phrase_id": pid, "nominal_snr_db": level, "stage": "до",
                     "filter": "нет", "order": np.nan, "cutoff_hz": np.nan,
                     "measured_snr_db": before, "delta_snr_db": 0.0,
                     "clipping": False, "comment": "исходная зашумлённая запись"},
                    {"phrase_id": pid, "nominal_snr_db": level, "stage": "после",
                     "filter": "Butterworth high-pass SOS + sosfiltfilt",
                     "order": FILTER_ORDER, "cutoff_hz": CUTOFF_HZ,
                     "measured_snr_db": after, "delta_snr_db": delta,
                     "clipping": clipped, "comment": comment}
                ])
            except Exception as exc:
                experiment_rows.append({"phrase_id": pid, "nominal_snr_db": level,
                                        "stage": "ошибка", "status": str(exc)})
        if len(noisy_paths) == 4:
            plot_phrase(pid, cp, noisy_paths, processed_paths, plots)

    exp = pd.DataFrame(experiment_rows)
    exp.to_csv(out / "experiments_24_rows.csv", index=False, encoding="utf-8-sig")

    # Автоматический текстовый отчёт только из реально полученных измерений.
    ok_inventory = inv[inv.get("status", pd.Series(dtype=str)) == "OK"] if not inv.empty else inv
    ok_exp = exp[exp.get("stage", pd.Series(dtype=str)) == "после"] if not exp.empty else exp
    complete_pairs = int(pairing["pair_complete"].sum())
    snr_summary = all_snr_df.groupby("nominal_snr_db")["measured_snr_db"].agg(["count", "mean", "std"]) if not all_snr_df.empty else pd.DataFrame()
    report = [
        "# Лабораторная работа №3 — вариант 05 «Городская улица»",
        "",
        "## Цель",
        "Исследовать влияние шума городской улицы на речевые записи NOIZEUS и экспериментально оценить один частотный фильтр.",
        "",
        "## Данные и проверка",
        f"- WAV-файлов с успешно прочитанными параметрами: {len(ok_inventory)}.",
        f"- Найдено полных пар clean/noisy из 120 ожидаемых: {complete_pairs}.",
        f"- Идентификаторы подробного анализа: {', '.join(args.phrases)}.",
        "- Исходные записи не перезаписывались.",
        "",
        "## Метод обработки",
        f"Применён цифровой фильтр Баттерворта верхних частот: порядок {FILTER_ORDER}, частота среза {CUTOFF_HZ:g} Гц, SOS-структура, двунаправленная фильтрация `sosfiltfilt`. Частота дискретизации и длина сигнала сохраняются.",
        "Выбор является проверяемой гипотезой: фильтр ослабляет низкочастотную часть сигнала, где может присутствовать дорожный гул, однако способен удалить и низкочастотные компоненты речи.",
        "",
        "## Измеренный SNR для всех пар",
        "SNR рассчитан относительно clean-эталона по формуле методических указаний: `10·log10(sum(clean²)/sum((clean-test)²))`.",
        ""
    ]
    if not snr_summary.empty:
        report += ["| Номинальная папка | Число пар | Средний измеренный SNR, дБ | Стандартное отклонение, дБ |",
                   "|---:|---:|---:|---:|"]
        for level, row in snr_summary.iterrows():
            report.append(f"| {int(level)} | {int(row['count'])} | {row['mean']:.2f} | {row['std']:.2f} |")
    else:
        report.append("Корректных пар для расчёта SNR не найдено.")
    report += ["", "## Результаты фильтрации", ""]
    if not ok_exp.empty:
        mean_delta = float(ok_exp["delta_snr_db"].mean())
        improved = int((ok_exp["delta_snr_db"] > 0).sum())
        report += [
            f"- Успешно обработано выбранных записей: {len(ok_exp)} из 12.",
            f"- Среднее изменение SNR: {mean_delta:.2f} дБ.",
            f"- Записей с положительным ΔSNR: {improved} из {len(ok_exp)}.",
            "- Отрицательное ΔSNR означает, что после фильтрации суммарная ошибка относительно чистого эталона выросла; это возможно из-за удаления полезных низкочастотных составляющих речи.",
            ""
        ]
        report += ["| Фраза | Папка SNR | SNR до, дБ | SNR после, дБ | ΔSNR, дБ | Клиппинг |",
                   "|---|---:|---:|---:|---:|---|"]
        for _, r in ok_exp.iterrows():
            before_rows = exp[(exp["phrase_id"] == r["phrase_id"]) &
                              (exp["nominal_snr_db"] == r["nominal_snr_db"]) &
                              (exp["stage"] == "до")]
            before = float(before_rows.iloc[0]["measured_snr_db"]) if not before_rows.empty else float("nan")
            report.append(f"| {r['phrase_id']} | {int(r['nominal_snr_db'])} | {before:.2f} | {r['measured_snr_db']:.2f} | {r['delta_snr_db']:.2f} | {'да' if r['clipping'] else 'нет'} |")
    else:
        report.append("Не получено успешных результатов фильтрации.")
    report += [
        "",
        "## Интерпретация и ограничения",
        "Сравнение средних значений по номинальным папкам показывает фактическое изменение измеренного SNR; оно не обязано совпадать с названием папки. Шум городской улицы может занимать широкую полосу частот и пересекаться со спектром речи, поэтому один верхнечастотный фильтр не способен полностью отделить речь от помехи.",
        "Окончательный вывод следует делать по таблице ΔSNR, спектрам, спектрограммам и прослушиванию исходных/обработанных файлов. Положительное ΔSNR — улучшение по выбранной метрике; отрицательное — ухудшение. В отчёте не предполагается, что фильтр обязан улучшить все 12 записей.",
        "",
        "## Полученные артефакты",
        "- `file_inventory.csv` — инвентаризация файлов.",
        "- `pairing_check.csv` — проверка пар.",
        "- `measured_snr_all.csv` — SNR для всех найденных пар.",
        "- `experiments_24_rows.csv` — сравнение до/после.",
        "- `processed/` — обработанные WAV.",
        "- `plots/` — графики waveform, FFT и спектрограмм.",
        "",
        "## Воспроизводимость",
        "Запуск: `python run_lab.py --dataset dataset --out results`. Параметры фильтра и список фраз указаны в начале скрипта и в таблице экспериментов."
    ]
    (out / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Готово. Инвентаризация: {len(inv)} файлов; полных пар: {complete_pairs}/120.")
    print(f"Результаты сохранены в: {out}")
    print("Откройте REPORT.md и проверьте таблицы/графики. Прослушайте 12 WAV в processed/.")


if __name__ == "__main__":
    main()
