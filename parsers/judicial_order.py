from datetime import datetime as _dt, timedelta
from typing import Dict, Any, List, Optional

from common.base_parser import BaseDocumentParser
from parsers.llm_prompts import JUDICIAL_ORDER


class JudicialOrderParser(BaseDocumentParser):
    doc_type_key = 0
    doc_type_name = "judicial_order"

    def get_prompt_config(self) -> Dict[str, Any]:
        return JUDICIAL_ORDER

    def format_output(
        self,
        merged: Dict[str, Any],
        filename: str,
        qr: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        effective = merged.get('effective_date', '')
        if not effective:
            base = merged.get('date') or merged.get('issue_date')
            if base:
                try:
                    effective = (_dt.strptime(base, '%d.%m.%Y')
                                 + timedelta(days=10)).strftime('%d.%m.%Y')
                except ValueError:
                    effective = ''

        qr_value = ' | '.join(qr) if qr else 'QR-код не найден'

        return {
            "Орган выдавший": merged.get('court', ''),
            "Дата ИД": merged.get('date', ''),
            "Номер ИД": merged.get('case_number', ''),
            "Номер кредитного договора": merged.get('contract_number', ''),
            "ФИО должника": merged.get('debtor_name', ''),
            "Дата рождения должника": merged.get('debtor_birth_date', ''),
            "Место рождения": merged.get('debtor_birth_place', ''),
            "Паспортные данные": merged.get('debtor_passport', ''),
            "ИНН Должника": merged.get('debtor_inn', ''),
            "Снилс должника": merged.get('debtor_snils', ''),
            "Адрес регистрации": merged.get('debtor_registration', ''),
            "Адрес проживания": merged.get('debtor_residence', ''),
            "Кредитор": merged.get('creditor', ''),
            "Сумма долга": merged.get('debt', ''),
            "Государственная пошлина": merged.get('duty', ''),
            "Дата получения ИД": merged.get('issue_date', ''),
            "Дата вступления в законную силу": effective,
            "QR": qr_value,
            "Документ": filename,
            "КПП Кредитора": merged.get('creditor_kpp', ''),
        }