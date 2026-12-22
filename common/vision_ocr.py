"""
Vision OCR через Ollama (OpenAI-совместимый API).

Поддерживаемые модели (должны быть установлены через `ollama pull`):
  - qwen2.5vl:7b        — рекомендуется, хорошее качество OCR на русском
  - minicpm-v:8b        — компактная альтернатива
  - llama3.2-vision:11b — тяжелее, но тоже хорошо
  - llava:13b           — самая старая, качество хуже

Уберите Tesseract из пайплайна полностью.
"""
import base64
import io
import time
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from openai import OpenAI


class VisionOCRConfig:
    OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
    VISION_MODEL = "qwen2.5vl:7b"
    MAX_RETRIES = 3
    RETRY_DELAY = 3
    TIMEOUT = 180          # vision-модели медленнее текстовых
    MAX_SIDE_PX = 2000     # resize: больше — лишние токены, меньше — теряются цифры
    JPEG_QUALITY = 85

    # Промпт — только OCR, никакой интерпретации
    OCR_PROMPT = (
        "Ты — OCR-система. Извлеки ВЕСЬ текст с изображения дословно, "
        "сохраняя порядок строк и абзацев. Не добавляй комментариев, "
        "не сокращай, не интерпретируй, не исправляй опечатки. "
        "Верни только текст, как он есть на изображении."
    )


class VisionOCR:
    """Обёртка для OCR-страниц через vision-модель Ollama."""

    def __init__(self, model: Optional[str] = None, lazy: bool = False):
        self.model = model or VisionOCRConfig.VISION_MODEL
        self.client: Optional[OpenAI] = None
        self._lazy = lazy
        if not lazy:
            self._init_client()

    def _ensure_client(self):
        if self.client is None:
            self._init_client()


    def _init_client(self):
        print(f"🔌 Подключение Vision OCR (модель {self.model})...")
        for attempt in range(VisionOCRConfig.MAX_RETRIES):
            try:
                self.client = OpenAI(
                    base_url=VisionOCRConfig.OLLAMA_BASE_URL,
                    api_key="ollama",
                    timeout=VisionOCRConfig.TIMEOUT,
                )
                models = [m.id for m in self.client.models.list()]
                print(f"✅ Vision OCR подключён. Доступные модели: {models}")

                if self.model not in models:
                    print(f"⚠️  Модель {self.model} не найдена.")
                    print(f"   Установите: ollama pull {self.model}")
                    print(f"   Или укажите другую: --vision-model minicpm-v:8b")
                    # Не падаем — попробуем при первом вызове
                return
            except Exception as e:
                print(f"⚠️  Попытка {attempt + 1}/{VisionOCRConfig.MAX_RETRIES}: {e}")
                if attempt < VisionOCRConfig.MAX_RETRIES - 1:
                    time.sleep(VisionOCRConfig.RETRY_DELAY)
        print("❌ Vision OCR не инициализирован")
        self.client = None

    @staticmethod
    def _preprocess(image: np.ndarray) -> np.ndarray:
        """Resize до MAX_SIDE_PX. Возвращает BGR."""
        if image is None or image.size == 0:
            return image
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        h, w = image.shape[:2]
        if max(h, w) > VisionOCRConfig.MAX_SIDE_PX:
            scale = VisionOCRConfig.MAX_SIDE_PX / max(h, w)
            image = cv2.resize(
                image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        return image

    @staticmethod
    def _to_base64(image: np.ndarray) -> str:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(
            buf,
            format='JPEG',
            quality=VisionOCRConfig.JPEG_QUALITY,
        )
        return base64.b64encode(buf.getvalue()).decode('ascii')

    def extract_text(self, image: np.ndarray) -> str:
        """Основной метод — извлекает текст с картинки."""
        self._ensure_client()
        if self.client is None:
            print("   ❌ Vision OCR не инициализирован")
            return ""
        if image is None or image.size == 0:
            return ""

        image = self._preprocess(image)
        b64 = self._to_base64(image)

        for attempt in range(VisionOCRConfig.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "text",
                             "text": VisionOCRConfig.OCR_PROMPT},
                            {"type": "image_url",
                             "image_url": {
                                 "url": f"data:image/jpeg;base64,{b64}"
                             }},
                        ],
                    }],
                    temperature=0.0,
                    max_tokens=4000,
                )
                text = response.choices[0].message.content.strip()
                return text
            except Exception as e:
                print(f"   ⚠️  Vision OCR ошибка (попытка {attempt + 1}): {e}")
                if attempt < VisionOCRConfig.MAX_RETRIES - 1:
                    time.sleep(VisionOCRConfig.RETRY_DELAY)

        print(f"   ❌ Vision OCR не справился после "
              f"{VisionOCRConfig.MAX_RETRIES} попыток")
        return ""