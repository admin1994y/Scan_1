# common/base_parser.py
"""
Базовый парсер документа.

Пайплайн:
    extract_deterministic(text)  — regex-подсказки и fallback
          ↓
    call_llm(text, det)          — один вызов LLM на документ
          ↓
    merge(det, llm, filename)    — валидация + fallback + фиксы
          ↓
    format_output(merged, filename, qr)   — финальная схема JSON
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import json
import re


from common.field_extractors import (
    extract_inns, extract_ogrn, extract_kpp, extract_snils,
    extract_dates, extract_amounts, extract_case_number,
    extract_passport, extract_addresses, clean_court_name,
    normalize_date,
    validate_inn, validate_ogrn, validate_snils,
    is_likely_contract_number,
    is_valid_order_date, is_valid_birth_date,
    extract_court, extract_debtor_name, extract_creditor,
    extract_contract_number, extract_birth_place,
    extract_birth_date, extract_issue_date,
    extract_name_from_filename,
)
from common.llm_client import OllamaClient


class BaseDocumentParser(ABC):
    """Базовый парсер. Наследники задают get_prompt_config и format_output."""

    doc_type_key: int = -1
    doc_type_name: str = "unknown"

    MAX_TEXT_CHARS: int = 12000
    MAX_LLM_TOKENS: int = 3500

    def __init__(self, llm: OllamaClient):
        self.llm = llm

    @abstractmethod
    def get_prompt_config(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def format_output(
        self,
        merged: Dict[str, Any],
        filename: str,
        qr: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        ...

    def extract_deterministic(self, text: str) -> Dict[str, Any]:
        all_inns, kw_inns = extract_inns(text)
        return {
            'inns_all': all_inns,
            'inns_with_keyword': kw_inns,
            'inns_12': [
                x for x in kw_inns
                if len(x) == 12 and not is_likely_contract_number(x)
            ],
            'inns_10': [x for x in kw_inns if len(x) == 10],
            'ogrn': extract_ogrn(text),
            'kpp': extract_kpp(text),
            'snils': extract_snils(text),
            'dates': extract_dates(text),
            'amounts': extract_amounts(text),
            'case_number': extract_case_number(text),
            'passport': extract_passport(text),
            'addresses': extract_addresses(text),
            'birth_date': extract_birth_date(text),
            'issue_date': extract_issue_date(text),
            'court': extract_court(text),
            'debtor_name': extract_debtor_name(text),
            'creditor': extract_creditor(text),
            'contract_number': extract_contract_number(text),
            'birth_place': extract_birth_place(text),
        }

    def call_llm(self, text: str, det: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.get_prompt_config()
        det_hint = {
            'inns_12': det['inns_12'],
            'inns_10': det['inns_10'],
            'ogrn': det['ogrn'],
            'kpp': det['kpp'],
            'snils': det['snils'],
            'dates': det['dates'],
            'amounts': det['amounts'],
            'case_number': det['case_number'],
        }
        user_prompt = cfg['user_template'].format(
            deterministic_json=json.dumps(det_hint, ensure_ascii=False),
            text=text[: self.MAX_TEXT_CHARS],
        )
        return self.llm.call_json(
            system=cfg['system'],
            user=user_prompt,
            max_tokens=self.MAX_LLM_TOKENS,
            temperature=0.0,
        ) or {}

    def merge(
        self,
        det: Dict[str, Any],
        llm: Dict[str, Any],
        filename: str = '',
    ) -> Dict[str, Any]:
        out = dict(llm)

        # ИНН должника
        if out.get('debtor_inn'):
            if not validate_inn(str(out['debtor_inn'])):
                valid = [x for x in det['inns_12'] if validate_inn(x)]
                out['debtor_inn'] = valid[0] if valid else ''
        elif det['inns_12']:
            valid = [x for x in det['inns_12'] if validate_inn(x)]
            out['debtor_inn'] = valid[0] if valid else ''

        # ИНН кредитора
        if out.get('creditor_inn'):
            if not validate_inn(str(out['creditor_inn'])):
                valid = [x for x in det['inns_10'] if validate_inn(x)]
                out['creditor_inn'] = valid[0] if valid else ''
        elif det['inns_10']:
            valid = [x for x in det['inns_10'] if validate_inn(x)]
            out['creditor_inn'] = valid[0] if valid else ''

        # ОГРН / КПП / СНИЛС
        if (
            not out.get('creditor_ogrn')
            or not validate_ogrn(str(out.get('creditor_ogrn', '')))
        ):
            out['creditor_ogrn'] = det['ogrn'] or out.get('creditor_ogrn', '')
        if not out.get('creditor_kpp'):
            out['creditor_kpp'] = det['kpp'] or ''
        if (
            not out.get('debtor_snils')
            or not validate_snils(str(out.get('debtor_snils', '')))
        ):
            out['debtor_snils'] = det['snils'] or out.get('debtor_snils', '')

        # Даты: разделение date и birth_date
        llm_date = out.get('date', '')
        norm_date = normalize_date(llm_date) if llm_date else None

        if norm_date and is_valid_order_date(norm_date):
            out['date'] = norm_date
        else:
            if norm_date and is_valid_birth_date(norm_date):
                if not out.get('debtor_birth_date'):
                    out['debtor_birth_date'] = norm_date
            if det.get('issue_date') and is_valid_order_date(det['issue_date']):
                out['date'] = det['issue_date']
            else:
                out['date'] = ''

        if out.get('debtor_birth_date'):
            n = normalize_date(str(out['debtor_birth_date']))
            if n and is_valid_birth_date(n):
                out['debtor_birth_date'] = n
            else:
                out['debtor_birth_date'] = ''
        if not out.get('debtor_birth_date') and det.get('birth_date'):
            if is_valid_birth_date(det['birth_date']):
                out['debtor_birth_date'] = det['birth_date']

        if (
            out.get('date')
            and out.get('debtor_birth_date')
            and out['date'] == out['debtor_birth_date']
        ):
            out['date'] = ''

        # ФИО должника: LLM → regex → filename
        if not out.get('debtor_name'):
            if det.get('debtor_name'):
                out['debtor_name'] = det['debtor_name']
            elif filename:
                from_fn = extract_name_from_filename(filename)
                if from_fn:
                    out['debtor_name'] = from_fn

        # Нормализация падежа: "Семенова Владислава Николаевича" → "Семенов Владислав Николаевич"
        if out.get('debtor_name'):
            from common.field_extractors import normalize_fio_to_nominative
            out['debtor_name'] = normalize_fio_to_nominative(out['debtor_name'])

        # Суд
        if not out.get('court') and det.get('court'):
            out['court'] = det['court']
        if out.get('court'):
            out['court'] = clean_court_name(str(out['court']))

        # Кредитор
        if not out.get('creditor') and det.get('creditor'):
            out['creditor'] = det['creditor']

        # Номер договора
        if not out.get('contract_number') and det.get('contract_number'):
            out['contract_number'] = det['contract_number']

        # Место рождения
        if not out.get('debtor_birth_place') and det.get('birth_place'):
            out['debtor_birth_place'] = det['birth_place']

        # Номер дела
        if not out.get('case_number') and det.get('case_number'):
            out['case_number'] = det['case_number']

        # Паспорт
        if not out.get('debtor_passport') and det.get('passport'):
            out['debtor_passport'] = det['passport']

        # Адреса
        if (
            not out.get('debtor_registration')
            and not out.get('debtor_residence')
            and det.get('addresses')
        ):
            out['debtor_registration'] = det['addresses'][0]
            out['debtor_residence'] = det['addresses'][0]

        # Суммы
        if not out.get('debt') and det.get('amounts'):
            vals = []
            for a in det['amounts']:
                try:
                    vals.append((float(a.replace(',', '.')), a))
                except ValueError:
                    pass
            if vals:
                non_duty = [x for x in vals if abs(x[0] - 2000.0) > 0.01]
                if non_duty:
                    out['debt'] = max(non_duty, key=lambda x: x[0])[1]
                else:
                    out['debt'] = vals[0][1]

        if not out.get('duty') and det.get('amounts'):
            for a in det['amounts']:
                try:
                    if abs(float(a.replace(',', '.')) - 2000.0) < 0.01:
                        out['duty'] = a
                        break
                except ValueError:
                    pass

        # --- Фикс: LLM просуммировала долг + пошлину → debt = X + duty ---
        if out.get('debt') and out.get('duty'):
            try:
                debt_v = float(str(out['debt']).replace(',', '.').replace(' ', '').replace('\u00a0', ''))
                duty_v = float(str(out['duty']).replace(',', '.').replace(' ', '').replace('\u00a0', ''))
                for a in det.get('amounts', []):
                    try:
                        a_v = float(a.replace(',', '.'))
                    except ValueError:
                        continue
                    if abs(debt_v - (a_v + duty_v)) < 0.01 and abs(a_v - duty_v) > 0.01:
                        out['debt'] = a
                        break
            except (ValueError, TypeError):
                pass

        # --- Фикс: паспорт без префикса "серия X номер Y" ---
        if out.get('debtor_passport'):
            p = str(out['debtor_passport']).strip()
            m = re.match(r'^(\d{4})[\s,]+(\d{6})$', p)
            if m:
                out['debtor_passport'] = f"серия {m.group(1)} номер {m.group(2)}"

        # --- Фикс: issue_date == date (LLM продублировала) ---
        if out.get('issue_date') and out.get('date') and out['issue_date'] == out['date']:
            out['issue_date'] = ''




        # ТЛД → ТЛГ
        if (
            out.get('creditor')
            and 'ТЛД' in out['creditor']
            and 'ТЛГ' not in out['creditor']
        ):
            out['creditor'] = out['creditor'].replace('ТЛД', 'ТЛГ')

        # Защита: debt не должен совпадать с duty
        if (
                out.get('debt') and out.get('duty')
                and str(out['debt']) == str(out['duty'])
        ):
            # LLM/fallback ошибочно поставили госпошлину в долг.
            # Ищем в amounts что-то больше 2000.
            candidates = []
            for a in det.get('amounts', []):
                try:
                    v = float(a.replace(',', '.'))
                    if v > 2000.01:
                        candidates.append((v, a))
                except ValueError:
                    pass
            if candidates:
                out['debt'] = max(candidates)[1]
            else:
                out['debt'] = ''

        return out

    def process_text(
        self,
        text: str,
        filename: str = '',
        qr: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Основной пайплайн. Принимает qr и передаёт в format_output."""
        det = self.extract_deterministic(text)
        llm_result = self.call_llm(text, det)
        merged = self.merge(det, llm_result, filename=filename)

        try:
            return self.format_output(merged, filename, qr=qr)
        except TypeError as e:
            if 'qr' in str(e):
                return self.format_output(merged, filename)
            raise