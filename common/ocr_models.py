"""
OCR-модели и утилиты для рендера PDF-страниц.

Путь к Tesseract можно переопределить через переменную окружения
TESSERACT_CMD. По умолчанию — путь из вашего окружения.
"""
import os
import numpy as np
import cv2
import pytesseract
import fitz  # PyMuPDF
from PIL import Image

# --- Путь к Tesseract ---
_TESSERACT_DEFAULT = r'D:\Tesseract_OCR\tesseract.exe'
_tess_cmd = os.environ.get('TESSERACT_CMD', _TESSERACT_DEFAULT)
if os.path.exists(_tess_cmd):
    pytesseract.pytesseract.tesseract_cmd = _tess_cmd
else:
    # Не падаем при импорте — при первом вызове Tesseract сам сообщит ошибку
    print(f"⚠️  Tesseract не найден по пути: {_tess_cmd}")


def page_to_image(pdf_path: str, page_num: int = 0, dpi: int = 300) -> np.ndarray:
    """Рендерит страницу PDF в BGR-изображение (numpy array)."""
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_num]
        pix = page.get_pixmap(dpi=dpi)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    finally:
        doc.close()


def ocr_tesseract(image: np.ndarray) -> str:
    """Tesseract OCR для чистого печатного текста (русский)."""
    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    config = r'--oem 3 --psm 6 -l rus'
    return pytesseract.image_to_string(img, config=config).strip()


def ocr_olmocr(image: np.ndarray) -> str:
    """OlmOCR-2-7b (заглушка — fallback на Tesseract)."""
    return ocr_tesseract(image)


def ocr_glm(image: np.ndarray) -> str:
    """GLM-OCR (заглушка — fallback на Tesseract)."""
    return ocr_tesseract(image)


OCR_MODELS = {
    'tesseract': ocr_tesseract,
    'olmocr':    ocr_olmocr,
    'glm':       ocr_glm,
}