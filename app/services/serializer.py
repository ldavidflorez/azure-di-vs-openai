from typing import Any


def serialize_field(field) -> dict:
    """Serialize a single DocumentField to a JSON-serializable dict."""
    if field is None:
        return {"value": None, "confidence": None}

    value = extract_value(field)
    return {
        "value": value,
        "confidence": round(field.confidence, 4)
        if field.confidence is not None
        else None,
    }


def extract_value(field) -> Any:
    """Extract the typed value from a DocumentField."""
    if field is None:
        return None

    # Type dispatch — order matters
    if field.value_string is not None:
        return field.value_string
    if field.value_date is not None:
        return str(field.value_date)
    if field.value_number is not None:
        return field.value_number
    if field.value_currency is not None:
        return {
            "amount": field.value_currency.amount,
            "currency_code": getattr(field.value_currency, "currency_code", None),
        }
    if field.value_address is not None:
        addr = field.value_address
        return {
            k: v
            for k, v in {
                "house_number": getattr(addr, "house_number", None),
                "road": getattr(addr, "road", None),
                "city": getattr(addr, "city", None),
                "state": getattr(addr, "state", None),
                "postal_code": getattr(addr, "postal_code", None),
                "country_region": getattr(addr, "country_region", None),
                "street_address": getattr(addr, "street_address", None),
            }.items()
            if v is not None
        }
    if field.value_country_region is not None:
        return field.value_country_region
    if field.value_array is not None:
        return [serialize_field(item) for item in field.value_array]
    if field.value_object is not None:
        return {k: serialize_field(v) for k, v in field.value_object.items()}
    # Fallback to content
    return field.content


def serialize_document(document) -> dict:
    """Serialize an AnalyzedDocument to a JSON-serializable dict."""
    return {
        "doc_type": document.doc_type,
        "fields": {
            name: serialize_field(field)
            for name, field in (document.fields or {}).items()
        },
    }


def serialize_result(use_case: str, result) -> dict:
    """Serialize an AnalyzeResult to the API response format."""
    return {
        "use_case": use_case,
        "documents": [serialize_document(doc) for doc in (result.documents or [])],
    }


def normalize_openai_response(use_case: str, openai_json: dict) -> dict:
    """
    Normalize OpenAI extraction response to DI format.

    Args:
        use_case: "invoice", "receipt", or "identity"
        openai_json: Raw JSON dict from OpenAI

    Returns:
        {doc_type, fields} where fields: {name: {value, confidence: null}}
    """
    doc_type_map = {
        "invoice": "prebuilt-invoice",
        "receipt": "prebuilt-receipt",
        "identity": "prebuilt-identity",
    }

    fields = {}
    for field_name, value in openai_json.items():
        fields[field_name] = {
            "value": value,
            "confidence": None,
        }

    return {
        "doc_type": doc_type_map[use_case],
        "fields": fields,
    }
