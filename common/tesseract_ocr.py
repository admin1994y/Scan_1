"""
Tesseract OCR — быстрый движок для чистых сканов.
"""
import os
import numpy as np
import cv2
import pytesseract
from PIL import Image

_TESSERACT_DEFAULT = r'D:\Tesseract_OCR\tesseract.exe'
_tess_cmd = os.environ.get('TESSERACT_CMD', _TESSERACT_DEFAULT)
if os.path.exists(_tess_cmd):
    pytesseract.pytesseract.tesseract_cmd = _tess_cmd


def ocr_tesseract(
    image: np.ndarray,
    lang: str = 'rus',
    psm: int = 6,
) -> str:
    """Tesseract OCR для печатного русского текста."""
    if image is None or image.size == 0:
        return ''
    img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    config = f'--oem 3 --psm {psm} -l {lang}'
    try:
        return pytesseract.image_to_string(img, config=config).strip()
    except Exception as e:
        print(f"   ⚠️  Tesseract error: {e}")
        return ''