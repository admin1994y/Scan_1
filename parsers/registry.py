from parsers.judicial_order import JudicialOrderParser
from parsers.court_definition import CourtDefinitionParser

PARSER_REGISTRY = {
    0: JudicialOrderParser,    # судебный приказ
    1: CourtDefinitionParser,  # определение суда
}


def get_parser_class(doc_type_key: int):
    cls = PARSER_REGISTRY.get(doc_type_key)
    if not cls:
        raise ValueError(
            f"Неизвестный docType_key={doc_type_key}. "
            f"Доступные: {list(PARSER_REGISTRY.keys())}"
        )
    return cls