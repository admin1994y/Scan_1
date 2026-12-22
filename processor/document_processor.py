import os
import json
from typing import List, Dict, Any, Optional

from common.llm_client import OllamaClient
from common.vision_ocr import VisionOCR
from common.hybrid_ocr import HybridOCR, check_critical_fields
from common.pdf_loader import pdf_to_text
from parsers.registry import get_parser_class


class DocumentProcessor:
    """PDF/TXT → HybridOCR → LLM → поля → JSONL."""

    SUPPORTED_EXTENSIONS = ('.pdf', '.txt')

    def __init__(
        self,
        llm_model: Optional[str] = None,
        vision_model: Optional[str] = None,
        ocr_mode: str = 'auto',       # auto | tesseract | vision
        dpi: int = 300,
        force_ocr: bool = False,
    ):
        self.llm = OllamaClient(model=llm_model)
        # Vision ленивая — не грузим, пока не понадобится
        self.vision_ocr = VisionOCR(model=vision_model, lazy=True)
        self.hybrid_ocr = HybridOCR(
            vision_ocr=self.vision_ocr,
            dpi=dpi,
        )
        self.ocr_mode = ocr_mode
        self.dpi = dpi
        self.force_ocr = force_ocr

    # ---------- Режимы OCR ----------

    def _ocr_page_dispatch(self, image):
        """Выбор движка в зависимости от --ocr-mode."""
        if self.ocr_mode == 'tesseract':
            from common.tesseract_ocr import ocr_tesseract
            text = ocr_tesseract(image)
            gate = self.hybrid_ocr.quality_gate(text)
            return {'text': text, 'engine': 'tesseract', 'gate': gate}

        if self.ocr_mode == 'vision':
            text = self.vision_ocr.extract_text(image)
            return {'text': text, 'engine': 'vision', 'gate': None}

        # auto (default) — Tesseract с fallback на Vision
        return self.hybrid_ocr.extract_page(image)

    def _load_pdf(
            self, path: str,
            force_vision_ocr: bool = False,
            dpi_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        original_extract = self.hybrid_ocr.extract_page
        original_dpi = self.hybrid_ocr.dpi
        try:
            if dpi_override is not None:
                self.hybrid_ocr.dpi = dpi_override

            if force_vision_ocr or self.ocr_mode == 'vision':
                self.hybrid_ocr.extract_page = (
                    lambda img: {
                        'text': self.vision_ocr.extract_text(img),
                        'engine': 'vision',
                        'gate': None,
                    }
                )
            elif self.ocr_mode == 'tesseract':
                from common.tesseract_ocr import ocr_tesseract
                self.hybrid_ocr.extract_page = (
                    lambda img: {
                        'text': ocr_tesseract(img),
                        'engine': 'tesseract',
                        'gate': None,
                    }
                )
            return pdf_to_text(
                path,
                hybrid_ocr=self.hybrid_ocr,
                force_ocr=self.force_ocr,
            )
        finally:
            self.hybrid_ocr.extract_page = original_extract
            self.hybrid_ocr.dpi = original_dpi

    def _load_txt(self, path: str) -> Optional[Dict[str, Any]]:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"   ❌ Ошибка чтения TXT: {e}")
            return None
        parts = content.split("=" * 80, 1)
        text = parts[1].strip() if len(parts) > 1 else content.strip()
        return {
            'text': text,
            'num_pages': 1,
            'pages': [{'page': 1, 'text': text, 'engine': 'txt'}],
            'ocr_used': False,
            'any_vision': False,
            'qr': [],
            'qr_detected': False,
        }

    def _load_document(
            self, path: str,
            force_vision_ocr: bool = False,
            dpi_override: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        ext = os.path.splitext(path)[1].lower()
        if ext == '.pdf':
            return self._load_pdf(
                path,
                force_vision_ocr=force_vision_ocr,
                dpi_override=dpi_override,
            )
        if ext == '.txt':
            return self._load_txt(path)
        print(f"   ⚠️  Неподдерживаемое расширение: {ext}")
        return None

    # ---------- Основная обработка ----------

    def process_file(
            self,
            path: str,
            doc_type_key: int = 0,
            debug_text: bool = False,
            include_meta: bool = False,
    ) -> Optional[Dict[str, Any]]:
        print(f"\n📄 Обработка: {os.path.basename(path)} "
              f"(docType_key={doc_type_key})")

        loaded = self._load_document(path)
        if not loaded:
            return None

        text = loaded['text']
        qr = loaded.get('qr', [])

        if debug_text:
            print(f"\n   ============ OCR TEXT ============")
            print(text[:3000])
            print(f"   ==================================\n")

        if not text or len(text) < 50:
            print(f"   ⚠️  Текст слишком короткий ({len(text)} символов)")
            return None

        try:
            parser_cls = get_parser_class(doc_type_key)
            parser = parser_cls(self.llm)
            fields = parser.process_text(
                text, os.path.basename(path), qr=qr,
            )

            # ---------- Document-level Gate ----------
            # Если Tesseract справился «формально», но поля пустые —
            # переOCR'им всё через Vision и перепробуем.
            # ---------- Document-level Gate + DPI 300 retry ----------
            # ---------- Document-level Gate + DPI retry ----------
            gate = check_critical_fields(fields, min_present=4)  # 4 из 5, а не 3
            text_too_short = len(text) < 2000  # приказ — норма 2000+

            if not gate['pass'] or (text_too_short and not loaded.get('any_vision', False)):
                print(f"   ⚠️  Document Gate: поля {5 - len(gate['missing'])}/5, "
                      f"chars={len(text)} → retry DPI 400")
                reloaded = self._load_document(
                    path, force_vision_ocr=True, dpi_override=400,
                )
                if reloaded and reloaded['text'] and reloaded['text'] != text:
                    fields = parser.process_text(
                        reloaded['text'], os.path.basename(path), qr=qr,
                    )
                    loaded = reloaded
                    text = reloaded['text']
                    gate2 = check_critical_fields(fields, min_present=4)
                    print(f"   🔄 Vision 400: {5 - len(gate2['missing'])}/5, "
                          f"chars={len(text)}")

            result = dict(fields)
            if include_meta:
                result['_meta'] = {
                    'num_pages': loaded['num_pages'],
                    'ocr_used': loaded['ocr_used'],
                    'any_vision': loaded.get('any_vision', False),
                    'ocr_mode': self.ocr_mode,
                    'dpi': loaded.get('dpi', self.dpi) if loaded['ocr_used'] else None,
                    'qr_found': len(qr),
                    'pages': [
                        {
                            'page': p['page'],
                            'engine': p.get('engine', 'unknown'),
                            'chars': len(p['text']),
                        }
                        for p in loaded['pages']
                    ],
                }

            filled = sum(
                1 for k, v in fields.items()
                if v and v not in (
                    "QR-код не извлекается автоматически",
                    "QR-код не найден",
                )
            )
            print(f"   ✅ Заполнено полей: {filled}/{len(fields)}")
            return result
        except Exception as e:
            import traceback
            print(f"   ❌ Ошибка обработки: {e}")
            if debug_text:
                traceback.print_exc()
            return None

    def process_folder(
        self,
        folder_path: str,
        doc_type_key: int = 0,
        output_jsonl: str = 'results.jsonl',
        debug_text: bool = False,
    ) -> List[Dict[str, Any]]:
        print("=" * 60)
        print(f"ПАПКА: {folder_path}")
        print(f"Тип документа: docType_key={doc_type_key}")
        print(f"OCR mode: {self.ocr_mode}")
        print(f"LLM (поля): {self.llm.model}")
        print(f"Vision OCR: {self.vision_ocr.model} (lazy)")
        print("=" * 60)

        files = []
        for root, _, names in os.walk(folder_path):
            for name in sorted(names):
                if name.lower().endswith(self.SUPPORTED_EXTENSIONS):
                    files.append(os.path.join(root, name))

        if not files:
            print(f"❌ Нет PDF/TXT в {folder_path}")
            return []

        print(f"📑 Найдено файлов: {len(files)}\n")

        results = []
        for i, path in enumerate(files, 1):
            print(f"[{i}/{len(files)}]")
            result = self.process_file(
                path, doc_type_key, debug_text=debug_text,
            )
            if result:
                results.append(result)

        if results:
            with open(output_jsonl, 'w', encoding='utf-8') as f:
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(f"\n✅ Сохранено: {output_jsonl}")
            self._print_summary(results)

        return results

    def _print_summary(self, results: List[Dict[str, Any]]):
        print("\n" + "=" * 60)
        print("СВОДКА")
        print("=" * 60)
        print(f"Обработано: {len(results)}")
        if not results:
            return

        # Статистика по OCR-движку
        engines = {}
        for r in results:
            for p in r.get('_meta', {}).get('pages', []):
                e = p.get('engine', '?')
                engines[e] = engines.get(e, 0) + 1
        if engines:
            print(f"\nOCR-движки (страниц):")
            for e, c in sorted(engines.items(), key=lambda x: -x[1]):
                print(f"  {e:20} {c}")

        fields = [k for k in results[0].keys() if not k.startswith('_')]
        print("\nЗаполненность полей:")
        for field in fields:
            count = sum(1 for r in results if r.get(field))
            pct = (count / len(results)) * 100
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"  {field:35} {bar} {pct:5.1f}% ({count}/{len(results)})")