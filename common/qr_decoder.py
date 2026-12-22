"""
Декодирование QR-кодов из сканированных PDF.

Сканированный QR = картинка на странице PDF.
Требует:
  - DPI рендера 400+ (при 300 dpi мелкий QR превращается в кашу)
  - preprocessing: grayscale → Otsu → adaptive → denoise → resize
  - два детектора: pyzbar (ZBar) + cv2.QRCodeDetector (OpenCV)
  - разные масштабы: оригинал, 2x (мелкие QR), 0.5x (шумные)
  - диагностика: отличить «QR нет» от «QR есть, но не читается»
"""
import cv2
import numpy as np
import fitz

try:
    from pyzbar import pyzbar
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False
    print("⚠️  pyzbar не установлен: pip install pyzbar")


# ---------- Детекторы ----------

def _decode_pyzbar(img: np.ndarray) -> list:
    if not PYZBAR_AVAILABLE:
        return []
    texts = []
    try:
        for d in pyzbar.decode(img):
            if d.type != 'QRCODE':
                continue
            for enc in ('utf-8', 'cp1251', 'latin-1'):
                try:
                    t = d.data.decode(enc)
                    if t:
                        texts.append(t)
                    break
                except UnicodeDecodeError:
                    continue
    except Exception:
        pass
    return texts


def _decode_cv2(img: np.ndarray):
    """
    Возвращает (texts: list, qr_detected_but_failed: bool).
    cv2.QRCodeDetector умеет отличать «нашли паттерн, но не прочли»
    от «QR вообще нет».
    """
    texts, failed = [], False
    try:
        detector = cv2.QRCodeDetector()
        try:
            text, points, _ = detector.detectAndDecode(img)
            if text:
                texts.append(text)
            elif points is not None and len(points) > 0:
                failed = True
        except Exception:
            pass
    except Exception:
        pass
    return texts, failed


# ---------- Препроцессинг ----------

def _preprocess_variants(gray: np.ndarray):
    """Список (name, image) для попыток декодирования."""
    out = [('original', gray)]

    try:
        _, otsu = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append(('otsu', otsu))
    except Exception:
        pass

    try:
        adapt = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 5)
        out.append(('adaptive', adapt))
    except Exception:
        pass

    try:
        den = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        out.append(('denoised', den))
    except Exception:
        pass

    try:
        h, w = gray.shape[:2]
        out.append(('scaled_2x', cv2.resize(
            gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)))
    except Exception:
        pass

    try:
        h, w = gray.shape[:2]
        out.append(('scaled_0.5x', cv2.resize(
            gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)))
    except Exception:
        pass

    try:
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
        out.append(('sharpened', sharp))
    except Exception:
        pass

    return out


# ---------- Декод одного изображения ----------

def decode_qr_from_image(image: np.ndarray, deep_scan: bool = True) -> dict:
    """
    Returns:
        {'texts': [...], 'qr_detected': bool, 'attempts': int}
    """
    res = {'texts': [], 'qr_detected': False, 'attempts': 0}

    if image is None or image.size == 0:
        return res

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
        if image.ndim == 3 else image

    # Быстрый проход — оригинал
    for t in _decode_pyzbar(gray):
        if t not in res['texts']:
            res['texts'].append(t)
    cv_txt, cv_fail = _decode_cv2(gray)
    for t in cv_txt:
        if t not in res['texts']:
            res['texts'].append(t)
    res['qr_detected'] = bool(res['texts']) or cv_fail
    res['attempts'] += 2

    if res['texts'] or not deep_scan:
        return res

    # Глубокий проход — все препроцессинги
    for _name, variant in _preprocess_variants(gray):
        res['attempts'] += 1

        for t in _decode_pyzbar(variant):
            if t not in res['texts']:
                res['texts'].append(t)

        cv_txt, cv_fail = _decode_cv2(variant)
        for t in cv_txt:
            if t not in res['texts']:
                res['texts'].append(t)
        if cv_fail:
            res['qr_detected'] = True

        if res['texts']:
            break

    return res


# ---------- PDF ----------

def decode_qr_from_pdf(
    pdf_path: str,
    dpi: int = 400,
    verbose: bool = False,
) -> dict:
    """
    Ищет QR во всех страницах PDF.

    Args:
        dpi: 400+ для сканированных QR (мелкий QR ~ 1.5 см = 236 px
             при 400 dpi — минимум для надёжного чтения)
        verbose: печатать постраничную диагностику

    Returns:
        {
          'texts': [str, ...],
          'qr_detected': bool,       # паттерн найден (даже если не прочли)
          'pages_scanned': int,
          'diagnostics': [{page, attempts, found, qr_detected}, ...],
        }
    """
    result = {
        'texts': [], 'qr_detected': False,
        'pages_scanned': 0, 'diagnostics': [],
    }

    doc = fitz.open(pdf_path)
    try:
        for i in range(doc.page_count):
            page = doc[i]
            diag = {
                'page': i + 1, 'attempts': 0,
                'found': 0, 'qr_detected': False,
            }

            try:
                pix = page.get_pixmap(dpi=dpi)
                img = np.frombuffer(
                    pix.samples, dtype=np.uint8
                ).reshape(pix.height, pix.width, 3)
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            except Exception as e:
                if verbose:
                    print(f"   ⚠️  Рендер стр. {i + 1}: {e}")
                result['diagnostics'].append(diag)
                continue

            # 1. Основной проход по странице
            r = decode_qr_from_image(bgr, deep_scan=True)
            diag['attempts'] += r['attempts']
            diag['found'] = len(r['texts'])
            diag['qr_detected'] = r['qr_detected']
            for t in r['texts']:
                if t not in result['texts']:
                    result['texts'].append(t)
            if r['qr_detected']:
                result['qr_detected'] = True

            # 2. Встроенные изображения (для PDF с растровыми вставками)
            if not r['texts']:
                try:
                    for info in page.get_images(full=True):
                        try:
                            base = doc.extract_image(info[0])
                            arr = np.frombuffer(
                                base['image'], dtype=np.uint8)
                            emb = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if emb is None:
                                continue
                            er = decode_qr_from_image(emb, deep_scan=True)
                            diag['attempts'] += er['attempts']
                            for t in er['texts']:
                                if t not in result['texts']:
                                    result['texts'].append(t)
                            if er['qr_detected']:
                                result['qr_detected'] = True
                        except Exception:
                            pass
                except Exception:
                    pass

            result['pages_scanned'] += 1
            result['diagnostics'].append(diag)

            if verbose:
                print(f"   Стр. {i + 1}: attempts={diag['attempts']}, "
                      f"found={diag['found']}, "
                      f"qr_detected={diag['qr_detected']}")

            if result['texts']:
                break
    finally:
        doc.close()

    return result