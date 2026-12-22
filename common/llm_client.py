"""
Обёртка Ollama через OpenAI-совместимый API.
Автовыбор из доступных моделей по приоритетному списку.
"""
import json
import time
from typing import Optional, Dict, Any, List

from openai import OpenAI


class LLMConfig:
    OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
    MAX_RETRIES = 5
    RETRY_DELAY = 3
    TIMEOUT = 180

    # Приоритет для TEXT-задач (извлечение полей).
    # Первая найденная среди установленных — используется.
    PREFERRED_MODELS: List[str] = [
        "qwen2.5:14b",
        "qwen3.5:latest",    # ← у вас есть
        "gemma4:12b",        # ← у вас есть
        "qwen2.5:7b",
        "qwen3.5:4b",        # ← у вас есть
        "qwen3.8:27b",       # очень большая, медленная
    ]


class OllamaClient:
    def __init__(self, model: Optional[str] = None):
        self.model = model
        self.client: Optional[OpenAI] = None
        self.available_models: List[str] = []
        self._init_client()

    def _init_client(self):
        print("🔌 Подключение к Ollama...")
        for attempt in range(LLMConfig.MAX_RETRIES):
            try:
                self.client = OpenAI(
                    base_url=LLMConfig.OLLAMA_BASE_URL,
                    api_key="ollama",
                    timeout=LLMConfig.TIMEOUT,
                )
                self.available_models = [
                    m.id for m in self.client.models.list()
                ]
                print(f"✅ Доступные модели: {self.available_models}")

                # 1. Явно заданная модель
                if self.model:
                    if self.model in self.available_models:
                        print(f"✅ Использую указанную модель: {self.model}")
                        return
                    print(f"⚠️  Модель {self.model} не найдена, ищу из списка...")

                # 2. Автовыбор из приоритетного списка
                for candidate in LLMConfig.PREFERRED_MODELS:
                    if candidate in self.available_models:
                        self.model = candidate
                        print(f"✅ Автовыбор: {self.model}")
                        return

                # 3. Ничего не подошло — первая доступная
                if self.available_models:
                    self.model = self.available_models[0]
                    print(f"⚠️  Использую первую доступную: {self.model}")
                    return

                print("❌ Нет установленных моделей в Ollama")
                print("   Установите: ollama pull qwen3.5:latest")
                self.client = None
                return

            except Exception as e:
                print(f"⚠️  Попытка {attempt + 1}/{LLMConfig.MAX_RETRIES}: {e}")
                if attempt < LLMConfig.MAX_RETRIES - 1:
                    time.sleep(LLMConfig.RETRY_DELAY)
        print("❌ Не удалось подключиться к Ollama")
        self.client = None

    def call_json(
        self,
        system: str,
        user: str,
        max_tokens: int = 2000,
        temperature: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        if not self.client or not self.model:
            return None

        for attempt in range(LLMConfig.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body={
                        "top_p": 0.9,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "format": "json",
                        "reasoning_effort": "none",
                    },
                )

                # --- DEBUG (удалить после отладки) ---
                _msg = response.choices[0].message
                print(f"   🔍 RAW content: {repr((_msg.content or '')[:300])}")
                print(f"   🔍 RAW thinking: {repr((getattr(_msg, 'thinking', '') or '')[:300])}")
                # --- /DEBUG ---


                text = response.choices[0].message.content.strip()
                if "```json" in text:
                    text = text.split("```json")[1].split("```")[0]
                elif "```" in text:
                    text = text.split("```")[1].split("```")[0]
                return json.loads(text.strip())
            except json.JSONDecodeError as e:
                print(f"   ⚠️  JSON ошибка (попытка {attempt + 1}): {e}")
                if attempt < LLMConfig.MAX_RETRIES - 1:
                    time.sleep(LLMConfig.RETRY_DELAY)
            except Exception as e:
                print(f"   ⚠️  LLM ошибка (попытка {attempt + 1}): {e}")
                if attempt < LLMConfig.MAX_RETRIES - 1:
                    time.sleep(LLMConfig.RETRY_DELAY)
        return None