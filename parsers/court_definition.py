from typing import Dict, Any, List, Optional

from common.base_parser import BaseDocumentParser
from parsers.llm_prompts import COURT_DEFINITION


class CourtDefinitionParser(BaseDocumentParser):
    doc_type_key = 1
    doc_type_name = "court_definition"

    def get_prompt_config(self) -> Dict[str, Any]:
        return COURT_DEFINITION

    def format_output(
        self,
        merged: Dict[str, Any],
        filename: str,
        qr: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        qr_value = ' | '.join(qr) if qr else 'QR-код не найден'
        return {
            "Орган выдавший": merged.get('court', ''),
            "Дата определения": merged.get('date', ''),
            "Номер дела": merged.get('case_number', ''),
            "Судья": merged.get('judge', ''),
            "ФИО должника": merged.get('debtor_name', ''),
            "Дата рождения должника": merged.get('debtor_birth_date', ''),
            "ИНН Должника": merged.get('debtor_inn', ''),
            "Снилс должника": merged.get('debtor_snils', ''),
            "Адрес регистрации": merged.get('debtor_registration', ''),
            "Адрес проживания": merged.get('debtor_residence', ''),
            "Кредитор": merged.get('creditor', ''),
            "ИНН Кредитора": merged.get('creditor_inn', ''),
            "ОГРН Кредитора": merged.get('creditor_ogrn', ''),
            "КПП Кредитора": merged.get('creditor_kpp', ''),
            "Предмет определения": merged.get('subject', ''),
            "Резолютивная часть": merged.get('resolution', ''),
            "Срок обжалования": merged.get('appeal_period', ''),
            "Суд обжалования": merged.get('appeal_court', ''),
            "QR": qr_value,
            "Документ": filename,
        }