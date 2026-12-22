"""
Hybrid OCR: Tesseract (быстро) → Vision LLM (точный fallback).

Quality Gate решает, достаточно ли хорош Tesseract-результат
для конкретной страницы. Если нет — страница уходит в Vision.
"""
import re
from typing import Dict, Any, Optional

import numpy as np

from common.tesseract_ocr import ocr_tesseract
from common.vision_ocr import VisionOCR


# Ключевые слова, ожидаемые в судебных документах
DOMAIN_KEYWORDS = [
    'судебный приказ', 'судебный участок', 'мировой судья',
    'должник', 'взыскатель', 'кредитор',
    'решил', 'приказываю', 'определил', 'постановил',
    'государственная пошлина', 'задолженность',
]

# Номера дел: "2-1589/2025", "2-1477/2025", "2-1-2081/2025"
CASE_NUM_RE = re.compile(r'\b\d{1,2}[-–/]\d{1,6}[-–/]?\d{0,4}/\d{4}\b')
DATE_RE = re.compile(r'\b\d{2}\.\d{2}\.\d{4}\b')
INN_RE = re.compile(r'ИНН[:\s№]*\d{10,12}', re.IGNORECASE)


class HybridOCR:
    """
    Оркестратор OCR с fallback.

    Параметры Quality Gate:
        min_chars       — минимальная длина текста Tesseract
        min_words       — минимальное число русских слов (≥ 4 букв)
        min_keywords    — сколько доменных ключевых слов должно найтись
        min_numbers     — сколько структурированных чисел (дата/ИНН/№)
    """

    def __init__(
        self,
        vision_ocr: VisionOCR,
        tesseract_lang: str = 'rus',
        tesseract_psm: int = 6,
        dpi: int = 300,
        min_chars: int = 1200,
        min_words: int = 20,
        min_keywords: int = 1,
        min_numbers: int = 1,
    ):
        self.vision_ocr = vision_ocr
        self.tesseract_lang = tesseract_lang
        self.tesseract_psm = tesseract_psm
        self.dpi = dpi
        self.min_chars = min_chars
        self.min_words = min_words
        self.min_keywords = min_keywords
        self.min_numbers = min_numbers

    # ---------- Quality Gate ----------

    def quality_gate(self, text: str) -> Dict[str, Any]:
        """Проверяет, годится ли Tesseract-результат."""
        if not text or not text.strip():
            return {'pass': False, 'reason': 'empty'}

        s = text.strip()
        chars = len(s)

        if chars < self.min_chars:
            return {'pass': False, 'reason': f'too short ({chars})',
                    'chars': chars}

        ru_words = re.findall(r'[А-ЯЁа-яё]{4,}', s)
        if len(ru_words) < self.min_words:
            return {'pass': False, 'reason': f'few RU words ({len(ru_words)})',
                    'chars': chars, 'ru_words': len(ru_words)}

        low = s.lower()
        found_kw = [kw for kw in DOMAIN_KEYWORDS if kw in low]
        if len(found_kw) < self.min_keywords:
            return {'pass': False, 'reason': f'no keywords',
                    'chars': chars, 'ru_words': len(ru_words),
                    'keywords': found_kw}

        numbers = 0
        if DATE_RE.search(s):
            numbers += 1
        if INN_RE.search(s):
            numbers += 1
        if CASE_NUM_RE.search(s):
            numbers += 1
        if numbers < self.min_numbers:
            return {'pass': False, 'reason': 'no structured numbers',
                    'chars': chars, 'ru_words': len(ru_words),
                    'keywords': found_kw, 'numbers': numbers}

        return {
            'pass': True,
            'chars': chars,
            'ru_words': len(ru_words),
            'keywords': found_kw,
            'numbers': numbers,
        }

    # ---------- Основной метод ----------

    def extract_page(self, image: np.ndarray) -> Dict[str, Any]:
        """
        OCR одной страницы: Tesseract → gate → Vision если fail.

        Returns:
            {
                'text': str,
                'engine': 'tesseract' | 'vision',
                'gate': dict,           # результат quality_gate
                'tesseract_text': str,  # для отладки (если был fallback)
            }
        """
        # 1. Tesseract
        tess_text = ocr_tesseract(
            image, lang=self.tesseract_lang, psm=self.tesseract_psm,
        )
        gate = self.quality_gate(tess_text)

        if gate['pass']:
            return {
                'text': tess_text,
                'engine': 'tesseract',
                'gate': gate,
            }

        # 2. Vision fallback
        print(f"      ⚠️  Tesseract: {gate['reason']} → Vision")
        vision_text = self.vision_ocr.extract_text(image)

        return {
            'text': vision_text,
            'engine': 'vision',
            'gate': gate,
            'tesseract_text': tess_text,   # для сравнения
        }


# ---------- Document-level Gate ----------

CRITICAL_FIELDS = [
    'debtor_name', 'creditor', 'case_number', 'debt', 'debtor_inn',
]


def check_critical_fields(fields: Dict[str, Any], min_present: int = 3) -> Dict[str, Any]:
    """
    После парсинга проверяет, сколько критических полей заполнено.
    Если меньше min_present — документ нужно переOCR'ить через Vision.
    """
    present = [f for f in CRITICAL_FIELDS if fields.get(f)]
    missing = [f for f in CRITICAL_FIELDS if not fields.get(f)]
    return {
        'pass': len(present) >= min_present,
        'present': present,
        'missing': missing,
    }