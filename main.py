import argparse
import json
import os
import sys
import requests

from api.api_court import get_request
from parsers.registry import PARSER_REGISTRY


def check_ollama() -> bool:
    try:
        requests.get("http://127.0.0.1:11434", timeout=5)
        print("✅ Ollama сервер доступен")
        return True
    except Exception:
        print("❌ Ollama сервер НЕ доступен! Запустите: ollama serve")
        return False


def main() -> int:
    p = argparse.ArgumentParser(
        description="Обработка судебных документов (PDF/TXT) через Vision OCR + LLM"
    )
    p.add_argument('--doc-type', type=int, required=True,
                   help=f"Тип документа: {list(PARSER_REGISTRY.keys())}")
    p.add_argument('--folder', required=True,
                   help="Папка с .pdf / .txt")
    p.add_argument('--output', default=None,
                   help="Сохранить результаты в JSONL")
    p.add_argument('--pretty', action='store_true',
                   help="Вывести JSON в консоль")
    p.add_argument('--model', default=None,
                   help="Text LLM для извлечения полей (по умолчанию qwen2.5:14b)")
    p.add_argument('--vision-model', default='qwen2.5vl:7b',
                   help="Vision LLM для OCR (по умолчанию qwen2.5vl:7b). "
                        "Альтернативы: minicpm-v:8b, llama3.2-vision:11b")
    p.add_argument('--dpi', type=int, default=200,
                   help="DPI рендера страниц для Vision OCR (по умолчанию 300)")
    p.add_argument('--force-ocr', action='store_true',
                   help="Всегда Vision OCR, игнорировать текстовый слой PDF")
    p.add_argument('--ocr-mode', default='auto',
                   choices=['auto', 'tesseract', 'vision'],
                   help="auto (Tesseract→Vision fallback) | tesseract | vision")
    p.add_argument('--debug-text', action='store_true',
                   help="Показать сырой OCR-текст каждого документа")
    args = p.parse_args()

    if args.doc_type not in PARSER_REGISTRY:
        print(f"❌ Неизвестный docType_key={args.doc_type}. "
              f"Доступные: {list(PARSER_REGISTRY.keys())}")
        return 1
    if not os.path.isdir(args.folder):
        print(f"❌ Папка не найдена: {args.folder}")
        return 1
    if not check_ollama():
        return 1

    response = get_request(
        doc_type_key=args.doc_type,
        folder_path=args.folder,
        output_jsonl=args.output,
        ocr_mode=args.ocr_mode,
        vision_model=args.vision_model,
        dpi=args.dpi,
        force_ocr=args.force_ocr,
        llm_model=args.model,
        debug_text=args.debug_text,
    )

    print("\n" + "=" * 60)
    print("ИТОГ")
    print("=" * 60)

    if 'error' in response:
        print(f"❌ {response['error']}")
        return 1

    print(f"📁 Папка:       {response['folder']}")
    print(f"🔧 Тип:         {response['docType_name']} "
          f"(docType_key={response['docType_key']})")
    print(f"📑 Всего файлов: {response['total_files']}")
    print(f"✅ Обработано:   {response['processed']}")
    print(f"🎯 OCR mode:     {response.get('ocr_mode', '-')}")
    if response['errors']:
        print(f"\n⚠️  Ошибок: {len(response['errors'])}")
        for err in response['errors']:
            print(f"   - {err['file']}: {err['error']}")

    if args.pretty:
        print("\n📋 JSON:")
        print(json.dumps(response, ensure_ascii=False, indent=2))

    return 0


if __name__ == '__main__':
    sys.exit(main())