"""
Заглушка API для External/ApiCourt/getRequest.

Функция принимает docType_key и путь к папке. Обрабатывает все .pdf и .txt
в папке (рекурсивно) и возвращает список результатов.

Режимы OCR (--ocr-mode):
  auto      — Tesseract → fallback на Vision LLM (default)
  tesseract — только Tesseract (быстро, без Vision)
  vision    — только Vision LLM (точнее, медленнее)
"""
import os
import json
from typing import Dict, Any, List, Optional

from processor.document_processor import DocumentProcessor
from parsers.registry import PARSER_REGISTRY


def _collect_files(
    folder_path: str,
    extensions: tuple = ('.pdf', '.txt'),
) -> List[str]:
    """Рекурсивно собирает PDF и TXT файлы."""
    files = []
    for root, _, names in os.walk(folder_path):
        for name in sorted(names):
            if name.lower().endswith(extensions):
                files.append(os.path.join(root, name))
    return files


def get_request(
    doc_type_key: int,
    folder_path: str,
    output_jsonl: Optional[str] = None,
    ocr_mode: str = 'auto',
    vision_model: Optional[str] = None,
    dpi: int = 300,
    force_ocr: bool = False,
    llm_model: Optional[str] = None,
    debug_text: bool = False,
    include_meta: bool = False,
) -> Dict[str, Any]:
    """
    ЗАГЛУШКА. Обрабатывает все PDF/TXT из папки.

    Args:
        doc_type_key: 0 — судебный приказ, 1 — определение суда
        folder_path:  папка с документами
        output_jsonl: если указан — сохранить результаты в JSONL
        ocr_mode:     'auto' | 'tesseract' | 'vision'
        vision_model: модель Ollama для vision OCR (например qwen2.5vl:7b)
        dpi:          DPI рендера страниц для OCR
        force_ocr:    True — всегда OCR, игнорировать текстовый слой PDF
        llm_model:    модель Ollama для извлечения полей (qwen2.5:14b)
        debug_text:   печатать сырой OCR-текст каждого документа
    """
    # ---------- Валидация ----------
    if doc_type_key not in PARSER_REGISTRY:
        return {
            'error': f'Неизвестный docType_key={doc_type_key}',
            'supported': list(PARSER_REGISTRY.keys()),
        }
    if ocr_mode not in ('auto', 'tesseract', 'vision'):
        return {
            'error': f"ocr_mode должен быть 'auto' | 'tesseract' | 'vision', "
                     f"получено: {ocr_mode}",
        }
    if not os.path.isdir(folder_path):
        return {'error': f'Папка не найдена: {folder_path}'}

    parser_cls = PARSER_REGISTRY[doc_type_key]
    files = _collect_files(folder_path)

    if not files:
        return {
            'error': f'В папке нет PDF/TXT: {folder_path}',
            'folder': folder_path,
        }

    # ---------- Инициализация процессора ----------
    proc = DocumentProcessor(
        llm_model=llm_model,
        vision_model=vision_model,
        ocr_mode=ocr_mode,
        dpi=dpi,
        force_ocr=force_ocr,
    )

    print(f"\n📂 Папка: {folder_path}")
    print(f"📑 Файлов: {len(files)}")
    print(f"🔧 Тип: {parser_cls.doc_type_name} (docType_key={doc_type_key})")
    print(f"🎯 OCR mode: {ocr_mode}")
    print(f"🤖 Text LLM: {proc.llm.model}")
    print(f"👁  Vision OCR: {proc.vision_ocr.model} (lazy)")

    # ---------- Обработка ----------
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for i, path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {os.path.basename(path)}")
        try:
            res = proc.process_file(
                path,
                doc_type_key=doc_type_key,
                debug_text=debug_text,
                include_meta=include_meta,
            )
            if res is None:
                errors.append({
                    'file': os.path.basename(path),
                    'error': 'пустой или нераспознанный документ',
                })
            else:
                results.append(res)
        except Exception as e:
            errors.append({
                'file': os.path.basename(path),
                'error': str(e),
            })

    # ---------- Сохранение ----------
    if output_jsonl:
        with open(output_jsonl, 'w', encoding='utf-8') as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"\n💾 Результаты сохранены: {output_jsonl}")

    return {
        'docType_key': doc_type_key,
        'docType_name': parser_cls.doc_type_name,
        'folder': folder_path,
        'ocr_mode': ocr_mode,
        'total_files': len(files),
        'processed': len(results),
        'results': results,
        'errors': errors,
    }


# ---------- Будущий HTTP-эндпоинт ----------
def http_get_request(query: Dict[str, str]) -> Dict[str, Any]:
    """
    Обёртка для будущего Flask/FastAPI-роута.

    Пример: GET /External/ApiCourt/getRequest?docType_key=1&folder=D:/data
    """
    try:
        doc_type_key = int(query.get('docType_key', 0))
    except (TypeError, ValueError):
        return {'error': 'docType_key должен быть числом (0 или 1)'}

    folder = query.get('folder') or query.get('folder_path')
    if not folder:
        return {'error': 'Не указан параметр folder'}

    return get_request(
        doc_type_key=doc_type_key,
        folder_path=folder,
        ocr_mode=query.get('ocr_mode', 'auto'),
        vision_model=query.get('vision_model'),
        dpi=int(query.get('dpi', 300)),
        force_ocr=query.get('force_ocr', 'false').lower() == 'true',
        llm_model=query.get('llm_model'),
        debug_text=query.get('debug_text', 'false').lower() == 'true',
    )