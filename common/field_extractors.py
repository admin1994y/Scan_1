"""
Regex-экстракторы и валидаторы детерминированных полей.
Используются как подсказки для LLM и как fallback.
"""
import re
from typing import List, Optional, Tuple

MONTHS = {
    'января': '01', 'февраля': '02', 'марта': '03', 'апреля': '04',
    'мая': '05', 'июня': '06', 'июля': '07', 'августа': '08',
    'сентября': '09', 'октября': '10', 'ноября': '11', 'декабря': '12',
}

INN_KW_RE   = re.compile(r'ИНН[:\s№]*(\d{10,12})', re.IGNORECASE)
OGRN_KW_RE  = re.compile(r'ОГРН[:\s№]*(\d{13,15})', re.IGNORECASE)
KPP_KW_RE   = re.compile(r'КПП[:\s№]*(\d{9})', re.IGNORECASE)
SNILS_RE    = re.compile(r'(\d{3}[- ]\d{3}[- ]\d{3}[- ]\d{2})')

DATE_NUM_RE = re.compile(r'\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b')
DATE_TXT_RE = re.compile(
    r'\b(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|'
    r'августа|сентября|октября|ноября|декабря)\s+(\d{4})\b',
    re.IGNORECASE,
)

AMOUNT_RE = re.compile(
    r'(\d{1,3}(?:[\s\u00a0]?\d{3})*(?:[.,]\d{2})?)\s*'
    r'(?:рублей|руб\.?|[Рр]\b|копеек|коп\.?|₽|RUB|R\b)',
    re.IGNORECASE,
)

# Номера дел (все варианты из вашего кода)
CASE_PATTERNS = [
    r'(?:Дело|ДЕЛО)\s*[№#]?\s*(\d{1,2}\s*[-–]\s*\d{1,6}/\d{4}[-–]\d{1,2})',
    r'(?:Дело|ДЕЛО)\s*[№#]?\s*(\d{1,2}[-–]\d{1,6}/\d{1,3}[-–]\d{4})',
    r'(?:Дело|ДЕЛО)\s*[№#]?\s*(\d{1,2}/\d{1,2}[-–]\d{1,6}/\d{4})',
    r'(?:Дело|ДЕЛО)\s*[№#]?\s*(\d{1,2}[-–]\d{1,6}/\d{4})',
    r'(?:Производство|ПРОИЗВОДСТВО)\s*[№#]?\s*(\d{1,2}[-–]\d{1,2}[-–]\d{1,6}/\d{4})',
    r'(?:Производство|ПРОИЗВОДСТВО)\s*[№#]?\s*(\d{1,2}[-–]\d{1,6}/\d{4})',
    r'\b(\d{1,2}[-–]\d{1,2}[-–]\d{1,6}/\d{4})\b',
    r'\b(\d{1,2}[-–]\d{1,6}/\d{1,3}[-–]\d{4})\b',
    r'\b(\d{1,2}/\d{1,2}[-–]\d{1,6}/\d{4})\b',
    r'\b(\d{1,2}[-–]\d{1,6}/\d{4}[-–]\d{1,2})\b',
]


def validate_inn(inn: str) -> bool:
    if not inn or not inn.isdigit() or len(inn) not in (10, 12):
        return False

    def _chk(digits: str, weights: List[int]) -> int:
        return (sum(int(digits[i]) * weights[i] for i in range(len(weights))) % 11) % 10

    if len(inn) == 10:
        return _chk(inn, [2, 4, 10, 3, 5, 9, 4, 6, 8]) == int(inn[9])
    return (
        _chk(inn, [7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == int(inn[10])
        and _chk(inn, [3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8]) == int(inn[11])
    )


def validate_ogrn(ogrn: str) -> bool:
    if not ogrn or not ogrn.isdigit() or len(ogrn) not in (13, 15):
        return False
    div = 11 if len(ogrn) == 13 else 13
    return (int(ogrn[:-1]) % div) % 10 == int(ogrn[-1])


def validate_snils(snils: str) -> bool:
    d = re.sub(r'\D', '', snils)
    if len(d) != 11:
        return False
    total = sum(int(d[i]) * (9 - i) for i in range(9))
    if total < 100:
        c = total
    elif total in (100, 101):
        c = 0
    else:
        c = total % 101
        if c == 100:
            c = 0
    return c == int(d[9:11])


def is_likely_contract_number(num: str) -> bool:
    """Ваша эвристика: 12-значное число на '19'/'20' — скорее номер договора."""
    return bool(num) and num.isdigit() and len(num) == 12 and num.startswith(('19', '20'))


def extract_inns(text: str) -> Tuple[List[str], List[str]]:
    """(все ИНН-подобные, ИНН с ключевым словом)."""
    kw = list(dict.fromkeys(INN_KW_RE.findall(text)))
    all_nums = set(re.findall(r'\b\d{10}\b', text)) | set(re.findall(r'\b\d{12}\b', text))
    return list(all_nums), kw


def extract_ogrn(text: str) -> Optional[str]:
    matches = OGRN_KW_RE.findall(text)
    for m in matches:
        if validate_ogrn(m):
            return m
    return matches[0] if matches else None


def extract_kpp(text: str) -> Optional[str]:
    m = KPP_KW_RE.findall(text)
    return m[0] if m else None


def extract_snils(text: str) -> Optional[str]:
    matches = SNILS_RE.findall(text)
    for m in matches:
        if validate_snils(m):
            return m
    return matches[0] if matches else None


def extract_dates(text: str) -> List[str]:
    result = []
    for m in DATE_NUM_RE.finditer(text):
        d, mo, y = m.groups()
        if 1 <= int(d) <= 31 and 1 <= int(mo) <= 12:
            result.append(f"{int(d):02d}.{int(mo):02d}.{y}")
    for m in DATE_TXT_RE.finditer(text):
        d, mo_name, y = m.groups()
        mo = MONTHS.get(mo_name.lower())
        if mo:
            result.append(f"{int(d):02d}.{mo}.{y}")
    return result


def extract_amounts(text: str) -> List[str]:
    result = []
    for m in AMOUNT_RE.finditer(text):
        result.append(m.group(1).replace(' ', '').replace(',', '.'))
    return result


def extract_case_number(text: str) -> str:
    """Ваш поиск номера дела с валидацией года."""
    area = text[:2000]
    for pattern in CASE_PATTERNS:
        for m in re.finditer(pattern, area, re.IGNORECASE):
            num = re.sub(r'\s+', '', m.group(1))
            if re.search(r'[A-Za-z]{2,}', num):
                continue
            ym = re.search(r'/(\d{4})', num)
            if ym:
                year = int(ym.group(1))
                if year < 2020 or year > 2030:
                    continue
            if 5 < len(num) < 30:
                return num
    return ''


def extract_passport(text: str) -> str:
    patterns = [
        r'серия\s+(?:и\s+номер\s+)?паспорта[:\s]*(\d{4})\s*(?:номер\s*|\s+)(\d{6})',
        r'паспорт[:\s]*(?:серия\s*)?(\d{4})\s*(?:номер\s*|\s+)(\d{6})',
        r'паспорт\s+гражданина\s+Р[ФF][:\s]+серия\s*(\d{4})\s*(?:№|номер)?\s*(\d{6})',
        r'серия\s*(\d{4})\s*[,]?\s*номер\s*(\d{6})',
        r'(?:серия\s*)(\d{4})(?:[,\s]+номер\s*)(\d{6})',
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return f"серия {m.group(1)} номер {m.group(2)}"
    return ''



_ADDR_STOP = re.compile(
    r'\s*(?:паспорт|серия\s+(?:и\s+номер\s+)?паспорта|'
    r'ИНН\b|СНИЛС|дата\s+рождения|'
    r'место\s+рождения|место\s+регистрации)',
    re.IGNORECASE,
)


def extract_addresses(text: str) -> List[str]:
    patterns = [
        r'зарегистрирован[ао]?\s+по\s+адресу[:\s]*(.+?)(?=\n\n|$)',
        r'проживающ[а-я]+\s+по\s+адресу[:\s]*(.+?)(?=\n\n|$)',
        r'адрес\s+(?:регистрации|проживания)[:\s]*(.+?)(?=\n\n|$)',
        r'место\s+жительства[:\s]*(.+?)(?=\n\n|$)',
        r'место\s+регистрации[:\s]*(.+?)(?=\n\n|$)',
    ]
    out = []
    for p in patterns:
        # Работаем по исходному тексту (с \n), без склейки
        m = re.search(p, text, re.IGNORECASE | re.DOTALL)
        if m:
            addr = re.sub(r'\s+', ' ', m.group(1)).strip()
            stop = _ADDR_STOP.search(addr)
            if stop:
                addr = addr[:stop.start()].strip()
            addr = addr.rstrip(',;.').strip()
            if len(addr) > 10:
                out.append(addr)
    return out


def clean_court_name(raw: str) -> str:
    """Ваша очистка названия суда от адреса/URL/email."""
    if not raw:
        return ''
    s = re.sub(r'http[s]?://\S+', '', raw)
    s = re.sub(r'\S+@\S+', '', s)
    starts = [
        r',\s*\d{6}', r',\s*\d{3}\s*\d{3}', r',\s*г\.\s*[А-ЯЁ]',
        r',\s*ул\.\s*[А-ЯЁ]', r',\s*пр\.\s*[А-ЯЁ]', r',\s*пер\.\s*[А-ЯЁ]',
        r',\s*д\.\s*\d', r',\s*\d{3}[,\s]*\d{3}',
    ]
    positions = [len(s)]
    for p in starts:
        m = re.search(p, s)
        if m:
            positions.append(m.start())
    s = s[:min(positions)].rstrip(',')
    s = re.sub(r'\s+', ' ', s).strip().rstrip(',')
    s = re.split(r',\s*официальный сайт', s)[0].strip()
    s = re.split(r',\s*электронный адрес', s)[0].strip()
    return s


def normalize_date(raw: str) -> Optional[str]:
    if not raw:
        return None
    raw = str(raw).strip()
    m = DATE_NUM_RE.search(raw)
    if m:
        d, mo, y = m.groups()
        return f"{int(d):02d}.{int(mo):02d}.{y}"
    m = DATE_TXT_RE.search(raw)
    if m:
        d, mo_name, y = m.groups()
        mo = MONTHS.get(mo_name.lower())
        if mo:
            return f"{int(d):02d}.{mo}.{y}"
    return None

# ---------- Контекстное извлечение дат ----------
# (добавить в конец common/field_extractors.py)

BIRTH_DATE_PATTERNS = [
    r'(\d{2}\.\d{2}\.\d{4})\s*(?:г\.?\s*р\.?|года?\s+рождения)',
    r'(\d{2}\.\d{2}\.\d{4})\s*г\.?р\.?',
    r'родил[ась]+\s+(\d{2}\.\d{2}\.\d{4})',
    r'дата\s+рождения[:\s]*(\d{2}\.\d{2}\.\d{4})',
    r'(\d{2}\.\d{2}\.\d{4})\s*(?:г\.|года)\s+рождения',
]

# Дата судебного приказа: обычно в шапке, рядом с "судебный приказ",
# "Дело №", "от ...", или до "рассмотрев"
ISSUE_DATE_PATTERNS = [
    r'[Сс]удебный\s+приказ\s+от\s+(\d{2}\.\d{2}\.\d{4})',
    r'от\s+(\d{1,2}\s+января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря\s+\d{4})',
    r'«?(\d{1,2})»?\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+(\d{4})\s*г\.?',
    r'(\d{2}\.\d{2}\.\d{4})\s+[Сс]удебный',
]


def extract_birth_date(text: str) -> Optional[str]:
    """Дата рождения — ТОЛЬКО по контексту ('г.р.', 'года рождения', 'родился')."""
    if not text:
        return None
    for p in BIRTH_DATE_PATTERNS:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def extract_issue_date(text: str) -> Optional[str]:
    """Дата вынесения — по контексту 'судебный приказ от', '«N» month year'."""
    if not text:
        return None
    head = text[:2500]  # шапка документа
    for p in ISSUE_DATE_PATTERNS:
        m = re.search(p, head, re.IGNORECASE)
        if m:
            if m.lastindex and m.lastindex >= 3:
                # «15» сентября 2025
                d, mo_name, y = m.group(1), m.group(2), m.group(3)
                mo = MONTHS.get(mo_name.lower())
                if mo:
                    return f"{int(d):02d}.{mo}.{y}"
            elif m.lastindex == 1:
                # Готовая дата или фраза "25 сентября 2025"
                raw = m.group(1).strip()
                if re.match(r'\d{2}\.\d{2}\.\d{4}', raw):
                    return raw
                # "25 сентября 2025"
                m2 = re.search(r'(\d{1,2})\s+(\w+)\s+(\d{4})', raw)
                if m2:
                    mo = MONTHS.get(m2.group(2).lower())
                    if mo:
                        return f"{int(m2.group(1)):02d}.{mo}.{m2.group(3)}"
    return None


# ========================================================
# OCR-friendly версии (поддержка переносов строк)
# ========================================================

def _normalize_ws(text: str) -> str:
    """Склеивает строки, но сохраняет логические границы."""
    # \n → пробел; множественные пробелы → один
    return re.sub(r'\s+', ' ', text)


COURT_PATTERNS_OCR = [
    # "Судебный участок № 1 Неклиновского судебного района Ростовской области"
    r'(Судебный\s+участок\s*№?\s*\d+\s+[А-ЯЁ][^,]{5,150}?(?:области|края|района|округа|г\.\s*[А-ЯЁ][а-яё]+))',
    # "Мировой судья судебного участка № 2 Миллеровского судебного района"
    r'(Мировой\s+судья\s+судебного\s+участка\s*№?\s*\d+\s+[А-ЯЁ][^,]{5,150}?(?:области|края|района))',
    # "Судебный участок №1 Заводского района г. Орла"
    r'(Судебный\s+участок\s*№?\s*\d+\s+[А-ЯЁ][^,]{3,120}?г\.\s*[А-ЯЁ][а-яё]+)',
    # Fallback: только "Судебный участок №N ..."
    r'(Судебный\s+участок\s*№?\s*\d+[^,]{5,120})',
]


def extract_court(text: str) -> str:
    if not text:
        return ''
    head = _normalize_ws(text[:3000])
    for p in COURT_PATTERNS_OCR:
        m = re.search(p, head, re.IGNORECASE)
        if m:
            return clean_court_name(m.group(1).strip())
    return ''


DEBTOR_NAME_PATTERNS_OCR = [
    # "Должник: ФИО" / "Должник - ФИО" / "Должника ФИО"
    r'должник[ау]?\s*[:\-]?\s*([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
    # "с должника ФИО"
    r'(?:с|к)\s+должника\s*[:\-]?\s*([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
    # "Взыскать с ФИО"
    r'Взыскать\s+с\s+([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
    # "ФИО (ИНН ...)"
    r'([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)\s*\(\s*ИНН',
    # "ФИО, ДД.ММ.ГГГГ года рождения" / "г.р."
    r'([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)\s*,\s*\d{2}\.\d{2}\.\d{4}',
    # "Ф.И.О.: Фамилия Имя Отчество" (после шапки-таблицы)
    r'Ф\.?\s*И\.?\s*О\.?\s*[:\-]?\s*([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
]


def extract_debtor_name(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in DEBTOR_NAME_PATTERNS_OCR:
        m = re.search(p, s)
        if m:
            return m.group(1).strip()
    return ''


CREDITOR_PATTERNS_OCR = [
    # "ООО ПКО «ТЛГ»" / "ООО «ТЛГ»" / "ООО ПКО "ТЛГ""
    r'((?:ООО|АО|ПАО|ЗАО)\s+(?:ПКО\s+)?[«"]?[А-ЯЁ][А-ЯЁа-яё0-9\s\-]{1,60}?[»"]?)',
    # "Общество с ограниченной ответственностью «...»"
    r'((?:Общество\s+с\s+ограниченной\s+ответственностью|Акционерное\s+общество)\s+[«"]?[А-ЯЁ][^,.\n]{2,80}?[»"]?)',
]


def extract_creditor(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    candidates = []
    for p in CREDITOR_PATTERNS_OCR:
        for m in re.finditer(p, s, re.IGNORECASE):
            t = m.group(1).strip().rstrip(',.;')
            if len(t) > 10:
                candidates.append(t)
    if not candidates:
        return ''
    # Берём самое длинное (обычно полное)
    return max(candidates, key=len)


CONTRACT_PATTERNS_OCR = [
    r'(?:кредитному\s+договору|договору\s+займа|кредитный\s+договор|договор[ауя]?)'
    r'\s*(?:№|номер)?\s*([0-9][\d/\-]{3,})',
    r'договор[ауя]?\s*№\s*([0-9][\d/\-]{3,})',
    r'(?:кредитному\s+договору)\s*№\s*([0-9][\d/\-]{3,})\s*от',
]


def extract_contract_number(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in CONTRACT_PATTERNS_OCR:
        m = re.search(p, s, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return ''


BIRTH_PLACE_PATTERNS_OCR = [
    r'урожен[а-я]+\s+([А-ЯЁ][^,]{3,80}?(?:области|обл\.?|края|республики|г\.\s*[А-ЯЁ][а-яё]+))',
    r'место\s+рождения[:\s]+([А-ЯЁ][^\n]{3,100})',
    r'\d{2}\.\d{2}\.\d{4}\s*г\.?р\.?\s*,?\s*([А-ЯЁ][^,]{3,80}?(?:обл\.?|край|респ\.?))',
    r'\d{2}\.\d{2}\.\d{4}\s*г\.?р\.?\s+([А-ЯЁ][^,]{3,80})',
]

_BIRTH_PLACE_STOP = re.compile(
    r'\s*(?:место\s+жительства|место\s+регистрации|'
    r'серия\s+(?:и\s+номер\s+)?паспорта|паспорт|'
    r'ИНН\b|СНИЛС|адрес)',
    re.IGNORECASE,
)


def extract_birth_place(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in BIRTH_PLACE_PATTERNS_OCR:
        m = re.search(p, s, re.IGNORECASE)
        if m:
            r = m.group(1).strip()
            stop = _BIRTH_PLACE_STOP.search(r)
            if stop:
                r = r[:stop.start()]
            r = r.rstrip(',;.').strip()
            if len(r) > 3:
                return r
    return ''



BIRTH_DATE_PATTERNS_OCR = [
    r'(\d{2}\.\d{2}\.\d{4})\s*(?:г\.?\s*р\.?|года?\s+рождения)',
    r'(\d{2}\.\d{2}\.\d{4})\s*г\.?\s*р\.?',
    r'родил[ась]+\s+(\d{2}\.\d{2}\.\d{4})',
    r'дата\s+рождения[:\s]+(\d{2}\.\d{2}\.\d{4})',
]


def extract_birth_date(text: str) -> str:
    """Дата рождения — ТОЛЬКО с контекстом 'г.р.', 'года рождения'."""
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in BIRTH_DATE_PATTERNS_OCR:
        m = re.search(p, s, re.IGNORECASE)
        if m:
            return m.group(1)
    return ''


ISSUE_DATE_PATTERNS_OCR = [
    # "Дело № 2-1592/2025\n15.09.2025" — дата на следующей строке после № дела
    r'Дело\s*[№#]?\s*[\d/\-]+\s*\n\s*(\d{2}\.\d{2}\.\d{4})',
    # "Судебный приказ от 25.09.2025"
    r'[Сс]удебный\s+приказ\s+от\s+(\d{2}\.\d{2}\.\d{4})',
    # "«25» сентября 2025"
    r'[«"]?(\d{1,2})[»"]?\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+(\d{4})',
    # "25 сентября 2025 года"
    r'(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+(\d{4})\s*г',
]


def extract_issue_date(text: str) -> str:
    if not text:
        return ''
    # Важно: работаем по исходному тексту (с \n), а не по _normalize_ws
    head = text[:3000]
    for p in ISSUE_DATE_PATTERNS_OCR:
        m = re.search(p, head, re.IGNORECASE)
        if m:
            if m.lastindex and m.lastindex >= 3:
                d, mo_name, y = m.group(1), m.group(2), m.group(3)
                mo = MONTHS.get(mo_name.lower())
                if mo:
                    return f"{int(d):02d}.{mo}.{y}"
            elif m.lastindex == 1:
                return m.group(1)
    return ''


# ========================================================
# Валидаторы дат
# ========================================================
from datetime import datetime as _dt


def is_valid_order_date(date_str: str) -> bool:
    """Дата приказа: разумный диапазон — последние 20 лет."""
    try:
        _, _, y = date_str.split('.')
        year = int(y)
        return 2005 <= year <= _dt.now().year + 1
    except Exception:
        return False


def is_valid_birth_date(date_str: str) -> bool:
    """Дата рождения: возраст 10–100 лет."""
    try:
        _, _, y = date_str.split('.')
        age = _dt.now().year - int(y)
        return 10 <= age <= 100
    except Exception:
        return False


# ========================================================
# OCR-friendly контекстные экстракторы
# ========================================================

def _normalize_ws(text: str) -> str:
    """Склеивает переносы строк в пробелы."""
    return re.sub(r'\s+', ' ', text)


# --- Суд ---
COURT_PATTERNS_OCR = [
    r'(Судебный\s+участок\s*№?\s*\d+\s+[А-ЯЁ][^,]{5,150}?(?:области|края|района|округа|г\.\s*[А-ЯЁ][а-яё]+))',
    r'(Мировой\s+судья\s+судебного\s+участка\s*№?\s*\d+\s+[А-ЯЁ][^,]{5,150}?(?:области|края|района))',
    r'(Судебный\s+участок\s*№?\s*\d+\s+[А-ЯЁ][^,]{3,120}?г\.\s*[А-ЯЁ][а-яё]+)',
    r'(Судебный\s+участок\s*№?\s*\d+[^,]{5,120})',
]


def extract_court(text: str) -> str:
    if not text:
        return ''
    head = _normalize_ws(text[:3000])
    for p in COURT_PATTERNS_OCR:
        m = re.search(p, head, re.IGNORECASE)
        if m:
            return clean_court_name(m.group(1).strip())
    return ''


# --- ФИО должника ---
DEBTOR_NAME_PATTERNS_OCR = [
    # "Должник: ФИО" / "Должник - ФИО" / "Должника ФИО"
    r'должник[ау]?\s*[:\-]?\s*([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
    r'(?:с|к)\s+должника\s*[:\-]?\s*([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
    r'Взыскать\s+с\s+([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)',
    r'([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)\s*\(\s*ИНН',
    r'([А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+\s+[А-ЯЁ][а-яё\-]+)\s*,\s*\d{2}\.\d{2}\.\d{4}',
]


def extract_debtor_name(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in DEBTOR_NAME_PATTERNS_OCR:
        m = re.search(p, s)
        if m:
            return m.group(1).strip()
    return ''


# --- Кредитор ---
CREDITOR_PATTERNS_OCR = [
    # Квотированный вариант: ООО ПКО «ТЛГ», ООО «Ромашка»
    r'((?:ООО|АО|ПАО|ЗАО)\s+(?:ПКО\s+)?[«"][^»"\n]{2,80}[»"])',
    # Неквотированный: ООО ПКО ТЛГ (обрываем на , . ; \n ИНН ОГРН или конце)
    r'((?:ООО|АО|ПАО|ЗАО)\s+(?:ПКО\s+)?[А-ЯЁ][А-ЯЁа-яё0-9\s\-]{1,60}?(?=[,.;\n]|$|ИНН|ОГРН))',
    # Общество с ограниченной ответственностью «...»
    r'((?:Общество\s+с\s+ограниченной\s+ответственностью|Акционерное\s+общество)\s+[«"]?[А-ЯЁ][^,.\n]{2,80}?[»"]?)',
]


def extract_creditor(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    candidates = []
    for p in CREDITOR_PATTERNS_OCR:
        for m in re.finditer(p, s, re.IGNORECASE):
            t = m.group(1).strip().rstrip(',.;')
            if len(t) > 10:
                candidates.append(t)
    if not candidates:
        return ''
    return max(candidates, key=len)


# --- Номер договора ---
CONTRACT_PATTERNS_OCR = [
    r'(?:кредитному\s+договору|договору\s+займа|кредитный\s+договор|договор[ауя]?)'
    r'\s*(?:№|номер)?\s*([0-9][\d/\-]{3,})',
    r'договор[ауя]?\s*№\s*([0-9][\d/\-]{3,})',
    r'(?:кредитному\s+договору)\s*№\s*([0-9][\d/\-]{3,})\s*от',
]


def extract_contract_number(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in CONTRACT_PATTERNS_OCR:
        m = re.search(p, s, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return ''


# --- Место рождения ---
BIRTH_PLACE_PATTERNS_OCR = [
    r'урожен[а-я]+\s+([А-ЯЁ][^,]{3,80}?(?:области|обл\.?|края|республики|г\.\s*[А-ЯЁ][а-яё]+))',
    r'место\s+рождения[:\s]+([А-ЯЁ][^,]{3,80})',
    r'\d{2}\.\d{2}\.\d{4}\s*г\.?р\.?\s*,?\s*([А-ЯЁ][^,]{3,80}?(?:обл\.?|край|респ\.?|г\.\s*[А-ЯЁ]))',
    r'\d{2}\.\d{2}\.\d{4}\s*г\.?р\.?\s+([А-ЯЁ][^,]{3,80})',
]


def extract_birth_place(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in BIRTH_PLACE_PATTERNS_OCR:
        m = re.search(p, s, re.IGNORECASE)
        if m:
            r = m.group(1).strip().rstrip(',;.')
            if len(r) > 3:
                return r
    return ''


# --- Дата рождения ---
BIRTH_DATE_PATTERNS_OCR = [
    r'(\d{2}\.\d{2}\.\d{4})\s*(?:г\.?\s*р\.?|года?\s+рождения)',
    r'(\d{2}\.\d{2}\.\d{4})\s*г\.?\s*р\.?',
    r'родил[ась]+\s+(\d{2}\.\d{2}\.\d{4})',
    r'дата\s+рождения[:\s]+(\d{2}\.\d{2}\.\d{4})',
]


def extract_birth_date(text: str) -> str:
    if not text:
        return ''
    s = _normalize_ws(text)
    for p in BIRTH_DATE_PATTERNS_OCR:
        m = re.search(p, s, re.IGNORECASE)
        if m:
            return m.group(1)
    return ''


# --- Дата вынесения приказа ---
ISSUE_DATE_PATTERNS_OCR = [
    # "Дело № 2-1592/2025 15.09.2025" — на одной строке
    r'Дело\s*[№#]?\s*[\d/\-]+\s+(\d{2}\.\d{2}\.\d{4})',
    # "Дело № 2-1592/2025\n15.09.2025" — на следующей строке
    r'Дело\s*[№#]?\s*[\d/\-]+\s*\n\s*(\d{2}\.\d{2}\.\d{4})',
    # "Судебный приказ от 25.09.2025"
    r'[Сс]удебный\s+приказ\s+от\s+(\d{2}\.\d{2}\.\d{4})',
    # "«25» сентября 2025"
    r'[«"]?(\d{1,2})[»"]?\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+(\d{4})',
    r'(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+(\d{4})\s*г',
]


def extract_issue_date(text: str) -> str:
    if not text:
        return ''
    head = text[:3000]
    for p in ISSUE_DATE_PATTERNS_OCR:
        m = re.search(p, head, re.IGNORECASE)
        if m:
            if m.lastindex and m.lastindex >= 3:
                d, mo_name, y = m.group(1), m.group(2), m.group(3)
                mo = MONTHS.get(mo_name.lower())
                if mo:
                    return f"{int(d):02d}.{mo}.{y}"
            elif m.lastindex == 1:
                return m.group(1)
    return ''


# --- ФИО из имени файла ---
def extract_name_from_filename(filename: str) -> str:
    """
    Извлекает ФИО должника из имени файла.
    Примеры:
      "1552734-2_Акатьев Эдуард Васильевич.pdf" -> "Акатьев Эдуард Васильевич"
      "Судебный приказ-005.pdf" -> ""
    """
    if not filename:
        return ''
    name = filename.rsplit('.', 1)[0]
    if '_' in name:
        name = name.split('_', 1)[1]
    parts = name.strip().split()
    if len(parts) == 3 and all(p and p[0].isupper() for p in parts):
        return name.strip()
    return ''

def normalize_fio_to_nominative(fio: str) -> str:
    """
    Приводит ФИО из родительного/дательного/etc в именительный падеж.
    Требует pymorphy3 (pip install pymorphy3). Если не установлен — возвращает как есть.
    """
    if not fio or len(fio.split()) != 3:
        return fio
    try:
        import pymorphy3
        morph = pymorphy3.MorphAnalyzer()
    except ImportError:
        return fio

    words = fio.split()
    surname, name, patronymic = words

    # Пол определяем по отчеству (работает и для родительного, и для именительного)
    if patronymic.endswith(('овича', 'евича', 'ича',
                            'ович', 'евич', 'ич')):
        gender = 'masc'
    elif patronymic.endswith(('овна', 'евна', 'ична', 'инична',
                              'овны', 'евны', 'ичны', 'иничны')):
        gender = 'femn'
    else:
        gender = None

    result = []
    for word in words:
        parses = morph.parse(word)
        best = None
        for p in parses:
            tag = p.tag
            if 'NOUN' not in tag and 'ADJF' not in tag:
                continue
            if gender and gender not in tag:
                continue
            inflect_set = {'nomn'}
            if gender:
                inflect_set.add(gender)
            try:
                nom = p.inflect(inflect_set)
            except Exception:
                continue
            if nom:
                best = nom.word
                break

        if best is None:
            # Fallback — просто к именительному без учёта пола
            try:
                nom = parses[0].inflect({'nomn'})
                best = nom.word if nom else word
            except Exception:
                best = word

        result.append(best.capitalize())

    return ' '.join(result)