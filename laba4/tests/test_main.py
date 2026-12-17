import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import main


class ProcessingTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(main.normalize('  ПАРОЛЬ, «забыт»! Wi-Fi\nне работает. '),
                         'пароль забыт wi fi не работает')
        self.assertEqual(main.normalize(''), '')
        self.assertEqual(main.normalize('... — «»'), '')

    def test_csv_bom_and_quotes(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            path = Path(folder) / 'table.csv'
            rows = [{'text': 'Здравствуйте, пароль "забыт".', 'empty': ''}]
            main.write_csv(path, ['text', 'empty'], rows)
            self.assertTrue(path.read_bytes().startswith(b'\xef\xbb\xbf'))
            self.assertEqual(main.read_csv(path), rows)

    def test_local_path(self):
        self.assertEqual(main.local_path('audio/a.wav'), main.ROOT / 'audio' / 'a.wav')
        with self.assertRaises(ValueError):
            main.local_path('../outside.wav')

    def test_wav_format_and_empty(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            path = Path(folder) / 'clip.wav'
            for channels, rate, frames, valid in [(1, 16000, 100, True), (2, 16000, 100, False),
                                                   (1, 8000, 100, False), (1, 16000, 0, False)]:
                with wave.open(str(path), 'wb') as wav:
                    wav.setnchannels(channels)
                    wav.setsampwidth(2)
                    wav.setframerate(rate)
                    wav.writeframes(b'\0\0' * channels * frames)
                if valid:
                    self.assertEqual(main.wav_info(path)['frames'], 100)
                else:
                    with self.assertRaises(ValueError):
                        main.wav_info(path)

    def test_asr_completed_and_final_segments_and_new_instance(self):
        import vosk

        instances = []

        class FakeRecognizer:
            def __init__(self, model, rate):
                self.calls = 0
                instances.append(self)

            def SetWords(self, enabled):
                pass

            def AcceptWaveform(self, block):
                self.calls += 1
                return self.calls == 1

            def Result(self):
                return json.dumps({'text': 'начало'})

            def FinalResult(self):
                return json.dumps({'text': 'конец'})

        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            path = Path(folder) / 'clip.wav'
            with wave.open(str(path), 'wb') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b'\0\0' * 8000)
            with patch.object(vosk, 'KaldiRecognizer', FakeRecognizer):
                self.assertEqual(main.recognize(None, path)['text'], 'начало конец')
                main.recognize(None, path)
            self.assertEqual(len(instances), 2)

    def fixture(self, root):
        variant = root / 'variant'
        variant.mkdir()
        rows, cards = [], []
        for category in main.CLASSES:
            for letter, split in [('A', 'train'), ('B', 'test')]:
                for number in range(1, 5):
                    clip = f'V05-{category}-{letter}{number}'
                    row = dict(clip_id=clip, wav_path=f'audio/{clip}.wav', speaker_id='S01',
                               card_id=clip, category=category, split=split,
                               transcript_manual=f'Проблема {category} прошу помочь')
                    rows.append(row)
                    cards.append(dict(card_id=clip, category=category, split=split,
                                      scenario='Ситуация', category_name=category))
                    path = root / row['wav_path']
                    path.parent.mkdir(exist_ok=True)
                    with wave.open(str(path), 'wb') as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(16000)
                        wav.writeframes(b'\0\0' * 80000)
        plan = [dict(row, speaker_id='', transcript_manual='') for row in rows]
        main.write_csv(root / 'plan.csv', main.FIELDS, plan)
        main.write_csv(variant / 'plan.csv', main.FIELDS, plan)
        fields = ['card_id', 'category', 'category_name', 'split', 'scenario']
        main.write_csv(root / 'cards.csv', fields, cards)
        main.write_csv(variant / 'cards.csv', fields, cards)
        main.write_csv(root / 'dataset.csv', main.FIELDS, rows)
        return variant, rows

    def test_audit_complete_and_corrupted(self):
        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            root = Path(folder)
            variant, rows = self.fixture(root)
            with patch.object(main, 'ROOT', root), patch.object(main, 'VARIANT', variant):
                result = main.audit_data()
                self.assertTrue(result['ok'], result['errors'])
                self.assertEqual(result['new_test_speakers'], [])
                self.assertEqual(result['class_counts']['test']['account'], 4)
                rows[4]['card_id'] = rows[0]['card_id']
                rows[0]['speaker_id'] = ''
                rows[1]['transcript_manual'] = ''
                main.write_csv(root / 'dataset.csv', main.FIELDS, rows)
                result = main.audit_data()
                self.assertFalse(result['ok'])
                self.assertTrue(result['common_cards'])
                self.assertTrue(any('speaker_id' in e for e in result['errors']))
                self.assertTrue(any('transcript_manual' in e for e in result['errors']))

    def test_run_keeps_all_test_rows_including_empty_asr(self):
        from argparse import Namespace

        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            root = Path(folder)
            variant, rows = self.fixture(root)

            def fake_recognize(model, path):
                category = path.stem.split('-')[1]
                text = '' if path.stem == 'V05-account-B1' else f'Проблема {category} прошу помочь'
                return {'segments': [], 'final_result': {'text': text}, 'text': text}

            with patch.object(main, 'ROOT', root), patch.object(main, 'VARIANT', variant), \
                    patch.object(main, 'load_model', return_value=None), \
                    patch.object(main, 'recognize', side_effect=fake_recognize):
                main.run(Namespace(model='models/test', team='Тестовая группа'))
                predictions = main.read_csv(root / 'predictions.csv')
                self.assertEqual(len(predictions), 16)
                self.assertEqual(predictions[0]['transcript_asr'], '')
                metrics = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
                self.assertEqual(metrics['empty_asr'], 1)
                self.assertEqual(metrics['macro_f1_manual'], 1.0)
                for name in ['confusion_manual.csv', 'confusion_asr.csv']:
                    matrix = main.read_csv(root / name)
                    self.assertEqual([r['true_category'] for r in matrix], main.CLASSES)
                    self.assertEqual(sum(int(r[c]) for r in matrix for c in main.CLASSES), 16)

    def test_partial_run_is_explicitly_marked(self):
        from argparse import Namespace

        with tempfile.TemporaryDirectory(dir=main.ROOT) as folder:
            root = Path(folder)
            variant, rows = self.fixture(root)
            rows = [dict(row, speaker_id='UNKNOWN') for row in rows if row['clip_id'] != 'V05-account-A1']
            main.write_csv(root / 'dataset.csv', main.FIELDS, rows)
            main.write_json(root / 'transcript_provenance.json',
                            {row['clip_id']: {'verified_by_listening': False} for row in rows})
            with patch.object(main, 'ROOT', root), patch.object(main, 'VARIANT', variant), \
                    patch.object(main, 'load_model', return_value=None), \
                    patch.object(main, 'recognize', return_value={'text': '', 'segments': [], 'final_result': {'text': ''}}):
                main.run(Namespace(model='models/test', team='Тест', allow_incomplete=True))
                metrics = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
                self.assertTrue(metrics['provisional'])
                self.assertFalse(metrics['strict_audit_passed'])
                self.assertEqual(metrics['train_count'], 15)
                self.assertEqual(metrics['test_count'], 16)
                report = (root / 'report.txt').read_text(encoding='utf-8-sig')
                self.assertIn('Референсные тексты подготовлены редактированием результатов Vosk', report)
                self.assertNotIn('без проверки на слух', report)
                self.assertNotIn('Все голоса test встречались в train.', report)
                self.assertNotIn('Аудит пройден: все WAV', report)
                extra = dict(clip_id='V05-account-A1', wav_path='audio/V05-account-A1.wav',
                             speaker_id='UNKNOWN', card_id='V05-account-A1', category='account', split='train',
                             transcript_manual='Проблема account прошу помочь')
                rows.append(extra)
                main.write_csv(root / 'dataset.csv', main.FIELDS, rows)
                main.write_json(root / 'transcript_provenance.json',
                                {row['clip_id']: {'verified_by_listening': False} for row in rows})
                main.run(Namespace(model='models/test', team='Тест', allow_incomplete=True))
                metrics = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
                self.assertEqual(metrics['train_count'], 16)
                report = (root / 'report.txt').read_text(encoding='utf-8-sig')
                self.assertIn('Набор полный: 32 записи', report)
                self.assertNotIn('отсутствующая V05-account-A1 исключена', report)


if __name__ == '__main__':
    unittest.main()
