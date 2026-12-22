"""
Загрузка PDF → текст + QR.
OCR-стратегия контролируется HybridOCR.
"""
from typing import Dict, Any, Optional

import fitz
import cv2
import numpy as np

from common.hybrid_ocr import HybridOCR
from common.qr_decoder import decode_qr_from_pdf


def pdf_to_text(
    pdf_path: str,
    hybrid_ocr: HybridOCR,
    force_ocr: bool = False,
    min_layer_chars: int = 200,
    decode_qr: bool = True,
) -> Dict[str, Any]:
    """
    Returns:
        {
          'text': str,
          'num_pages': int,
          'pages': [{'page', 'text', 'engine'}],
          'ocr_used': bool,          # была ли хотя бы одна OCR-страница
          'any_vision': bool,        # использовался ли Vision
          'qr': [...],
          'qr_detected': bool,
        }
    """
    doc = fitz.open(pdf_path)
    try:
        pages = []
        any_ocr = False
        any_vision = False

        for i in range(doc.page_count):
            page = doc[i]
            layer_text = '' if force_ocr else (page.get_text('text') or '')

            if len(layer_text.strip()) >= min_layer_chars:
                pages.append({
                    'page': i + 1,
                    'text': layer_text.strip(),
                    'engine': 'layer',
                })
                continue

            # Рендер + hybrid OCR
            try:
                pix = page.get_pixmap(dpi=hybrid_ocr.dpi)
                img = np.frombuffer(
                    pix.samples, dtype=np.uint8
                ).reshape(pix.height, pix.width, 3)
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                res = hybrid_ocr.extract_page(bgr)
                pages.append({
                    'page': i + 1,
                    'text': res['text'],
                    'engine': res['engine'],
                    'gate': res.get('gate'),
                })
                any_ocr = True
                if res['engine'] == 'vision':
                    any_vision = True

                print(f"   📄 Стр. {i + 1}: {res['engine']} "
                      f"({len(res['text'])} символов)")
            except Exception as e:
                print(f"   ⚠️  OCR ошибка стр. {i + 1}: {e}")
                pages.append({
                    'page': i + 1, 'text': '',
                    'engine': 'failed', 'gate': None,
                })

        full_text = '\n\n'.join(p['text'] for p in pages if p['text'])
    finally:
        doc.close()

    # QR — отдельно, независимо от текста
    qr_results: list = []
    qr_detected = False
    if decode_qr:
        try:
            qr_result = decode_qr_from_pdf(pdf_path, dpi=400, verbose=False)
            qr_results = qr_result.get('texts', [])
            qr_detected = qr_result.get('qr_detected', False)
        except Exception as e:
            print(f"   ⚠️  QR decode error: {e}")

    return {
        'text': full_text,
        'num_pages': len(pages),
        'pages': pages,
        'ocr_used': any_ocr,
        'any_vision': any_vision,
        'qr': qr_results,
        'qr_detected': qr_detected,
        'dpi': hybrid_ocr.dpi,  # ← фактический DPI
    }