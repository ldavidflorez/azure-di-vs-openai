"""Test the serializer module in isolation with mock DocumentField objects."""

from unittest.mock import MagicMock
from app.services.serializer import (
    serialize_field,
    extract_value,
    serialize_document,
    serialize_result,
    normalize_openai_response,
)


class TestSerializeField:
    """RED: serialize_field produces correct JSON-serializable output"""

    def test_none_field_returns_value_none_confidence_none(self):
        """GREEN: None field → {"value": None, "confidence": None}"""
        result = serialize_field(None)
        assert result == {"value": None, "confidence": None}

    def test_value_string_extraction(self):
        """GREEN: value_string is extracted correctly"""
        field = MagicMock()
        field.value_string = "Hello World"
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.9999

        result = serialize_field(field)
        assert result == {"value": "Hello World", "confidence": 0.9999}

    def test_value_date_becomes_iso_string(self):
        """GREEN: value_date is converted to ISO string"""
        from datetime import date

        field = MagicMock()
        field.value_string = None
        field.value_date = date(2024, 3, 15)
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.95

        result = serialize_field(field)
        assert result == {"value": "2024-03-15", "confidence": 0.95}

    def test_value_number_zero_is_valid(self):
        """GREEN: value_number 0 is extracted (not falsy)"""
        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = 0  # Zero is valid!
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.9

        result = serialize_field(field)
        assert result == {"value": 0, "confidence": 0.9}

    def test_value_number_positive(self):
        """GREEN: value_number positive is extracted"""
        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = 42.5
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.88

        result = serialize_field(field)
        assert result == {"value": 42.5, "confidence": 0.88}

    def test_value_currency_becomes_amount_and_currency_code(self):
        """GREEN: value_currency is serialized to {"amount", "currency_code"}"""
        currency_mock = MagicMock()
        currency_mock.amount = 199.99
        currency_mock.currency_code = "USD"

        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = currency_mock
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.97

        result = serialize_field(field)
        assert result == {
            "value": {"amount": 199.99, "currency_code": "USD"},
            "confidence": 0.97,
        }

    def test_value_currency_missing_currency_code(self):
        """GREEN: currency with missing currency_code yields None for that field"""
        currency_mock = MagicMock(spec=[])  # No attributes at all
        currency_mock.amount = 50.0

        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = currency_mock
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.85

        result = serialize_field(field)
        assert result == {
            "value": {"amount": 50.0, "currency_code": None},
            "confidence": 0.85,
        }

    def test_value_address_includes_only_present_keys(self):
        """GREEN: value_address only includes non-None keys"""
        addr_mock = MagicMock()
        addr_mock.house_number = "123"
        addr_mock.road = "Main St"
        addr_mock.city = "Springfield"
        addr_mock.state = "IL"
        addr_mock.postal_code = "62701"
        addr_mock.country_region = "US"
        addr_mock.street_address = None

        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = addr_mock
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.91

        result = serialize_field(field)
        expected = {
            "house_number": "123",
            "road": "Main St",
            "city": "Springfield",
            "state": "IL",
            "postal_code": "62701",
            "country_region": "US",
        }
        assert "street_address" not in result["value"]
        assert result["value"] == expected
        assert result["confidence"] == 0.91

    def test_value_address_empty_when_all_none(self):
        """GREEN: value_address with all None fields yields empty dict"""
        addr_mock = MagicMock(spec=[])

        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = addr_mock
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.8

        result = serialize_field(field)
        assert result["value"] == {}

    def test_value_country_region(self):
        """GREEN: value_country_region is extracted"""
        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = "Mexico"
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.93

        result = serialize_field(field)
        assert result == {"value": "Mexico", "confidence": 0.93}

    def test_value_array_serializes_items(self):
        """GREEN: value_array items are recursively serialized"""
        item1 = MagicMock()
        item1.value_string = "Item A"
        item1.value_date = None
        item1.value_number = None
        item1.value_currency = None
        item1.value_address = None
        item1.value_country_region = None
        item1.value_array = None
        item1.value_object = None
        item1.content = "fallback"
        item1.confidence = 0.98

        item2 = MagicMock()
        item2.value_string = "Item B"
        item2.value_date = None
        item2.value_number = None
        item2.value_currency = None
        item2.value_address = None
        item2.value_country_region = None
        item2.value_array = None
        item2.value_object = None
        item2.content = "fallback"
        item2.confidence = 0.96

        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = [item1, item2]
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.94

        result = serialize_field(field)
        assert result["value"] == [
            {"value": "Item A", "confidence": 0.98},
            {"value": "Item B", "confidence": 0.96},
        ]
        assert result["confidence"] == 0.94

    def test_value_object_serializes_fields(self):
        """GREEN: value_object fields are recursively serialized"""
        sub_field = MagicMock()
        sub_field.value_string = "Nested Value"
        sub_field.value_date = None
        sub_field.value_number = None
        sub_field.value_currency = None
        sub_field.value_address = None
        sub_field.value_country_region = None
        sub_field.value_array = None
        sub_field.value_object = None
        sub_field.content = "fallback"
        sub_field.confidence = 0.99

        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = {"subKey": sub_field}
        field.content = "fallback"
        field.confidence = 0.92

        result = serialize_field(field)
        assert result["value"] == {
            "subKey": {"value": "Nested Value", "confidence": 0.99}
        }
        assert result["confidence"] == 0.92

    def test_confidence_rounding_to_4_decimals(self):
        """GREEN: confidence is rounded to 4 decimal places"""
        field = MagicMock()
        field.value_string = "test"
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.987654321

        result = serialize_field(field)
        assert result["confidence"] == 0.9877

    def test_confidence_none_yields_none(self):
        """GREEN: None confidence yields None (not error)"""
        field = MagicMock()
        field.value_string = "test"
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = None

        result = serialize_field(field)
        assert result == {"value": "test", "confidence": None}

    def test_fallback_to_content(self):
        """GREEN: no typed value → fallback to content string"""
        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "This is raw content"
        field.confidence = 0.5

        result = serialize_field(field)
        assert result == {"value": "This is raw content", "confidence": 0.5}


class TestExtractValue:
    """TRIANGULATE: extract_value dispatch order matters"""

    def test_extract_value_none_returns_none(self):
        """GREEN: None field → None"""
        assert extract_value(None) is None

    def test_extract_value_order_string_before_date(self):
        """GREEN: string takes priority over date"""
        field = MagicMock()
        field.value_string = "priority string"
        field.value_date = "2024-01-01"
        field.value_number = 999
        field.value_currency = MagicMock()
        field.value_address = MagicMock()
        field.value_country_region = "XX"
        field.value_array = []
        field.value_object = {}
        field.content = "fallback"

        assert extract_value(field) == "priority string"

    def test_extract_value_order_date_before_number(self):
        """GREEN: date takes priority over number"""
        field = MagicMock()
        field.value_string = None
        field.value_date = "2024-05-20"
        field.value_number = 42
        field.value_currency = MagicMock()
        field.value_address = MagicMock()
        field.value_country_region = "XX"
        field.value_array = []
        field.value_object = {}
        field.content = "fallback"

        assert extract_value(field) == "2024-05-20"


class TestSerializeDocument:
    """RED: serialize_document produces correct document dict"""

    def test_serialize_document_with_fields(self):
        """GREEN: document with fields → doc_type + serialized fields"""
        field = MagicMock()
        field.value_string = None
        field.value_date = None
        field.value_number = 150.00
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.95

        doc = MagicMock()
        doc.doc_type = "prebuilt-invoice"
        doc.fields = {"InvoiceTotal": field}

        result = serialize_document(doc)
        assert result == {
            "doc_type": "prebuilt-invoice",
            "fields": {
                "InvoiceTotal": {
                    "value": 150.00,
                    "confidence": 0.95,
                }
            },
        }

    def test_serialize_document_no_fields(self):
        """GREEN: document with no fields → empty fields dict"""
        doc = MagicMock()
        doc.doc_type = "prebuilt-receipt"
        doc.fields = None

        result = serialize_document(doc)
        assert result == {
            "doc_type": "prebuilt-receipt",
            "fields": {},
        }


class TestSerializeResult:
    """RED: serialize_result produces the full API response format"""

    def test_serialize_result_invoice(self):
        """GREEN: full result with use_case and documents array"""
        field = MagicMock()
        field.value_string = "Acme Corp"
        field.value_date = None
        field.value_number = None
        field.value_currency = None
        field.value_address = None
        field.value_country_region = None
        field.value_array = None
        field.value_object = None
        field.content = "fallback"
        field.confidence = 0.98

        doc = MagicMock()
        doc.doc_type = "prebuilt-invoice"
        doc.fields = {"VendorName": field}

        result_mock = MagicMock()
        result_mock.documents = [doc]

        result = serialize_result("invoice", result_mock)

        assert result == {
            "use_case": "invoice",
            "documents": [
                {
                    "doc_type": "prebuilt-invoice",
                    "fields": {
                        "VendorName": {
                            "value": "Acme Corp",
                            "confidence": 0.98,
                        }
                    },
                }
            ],
        }

    def test_serialize_result_no_documents(self):
        """GREEN: result with no documents → empty documents array"""
        result_mock = MagicMock()
        result_mock.documents = None

        result = serialize_result("receipt", result_mock)

        assert result == {
            "use_case": "receipt",
            "documents": [],
        }


class TestNormalizeOpenAIResponse:
    """RED: normalize_openai_response converts OpenAI JSON to DI format from spec"""

    def test_invoice_response_normalizes_to_di_format(self):
        """GREEN: invoice fields → {doc_type: prebuilt-invoice, fields: {name: {value, confidence: null}}}"""
        openai_data = {
            "VendorName": "Acme Corp",
            "InvoiceTotal": 199.99,
        }

        result = normalize_openai_response("invoice", openai_data)

        assert result["doc_type"] == "prebuilt-invoice"
        assert "fields" in result
        assert result["fields"]["VendorName"]["value"] == "Acme Corp"
        assert result["fields"]["InvoiceTotal"]["value"] == 199.99
        # All fields have null confidence
        assert result["fields"]["VendorName"]["confidence"] is None
        assert result["fields"]["InvoiceTotal"]["confidence"] is None

    def test_receipt_response_normalizes_to_di_format(self):
        """GREEN: receipt fields → doc_type is prebuilt-receipt"""
        openai_data = {
            "MerchantName": "Starbucks",
            "Total": 12.50,
        }

        result = normalize_openai_response("receipt", openai_data)

        assert result["doc_type"] == "prebuilt-receipt"
        assert result["fields"]["MerchantName"]["value"] == "Starbucks"
        assert result["fields"]["Total"]["value"] == 12.50
        assert result["fields"]["MerchantName"]["confidence"] is None

    def test_identity_response_normalizes_to_di_format(self):
        """GREEN: identity fields → doc_type is prebuilt-identity"""
        openai_data = {
            "FirstName": "John",
            "LastName": "Doe",
            "DocumentNumber": "AB123456",
        }

        result = normalize_openai_response("identity", openai_data)

        assert result["doc_type"] == "prebuilt-identity"
        assert result["fields"]["FirstName"]["value"] == "John"
        assert result["fields"]["DocumentNumber"]["value"] == "AB123456"
        assert result["fields"]["DocumentNumber"]["confidence"] is None

    def test_all_fields_have_null_confidence(self):
        """GREEN: any OpenAI response → every field has confidence=null"""
        openai_data = {
            "Field1": "value1",
            "Field2": 123,
            "Field3": None,
        }

        result = normalize_openai_response("invoice", openai_data)

        for field_name in openai_data:
            assert result["fields"][field_name]["confidence"] is None

    def test_empty_openai_response(self):
        """GREEN: empty dict → doc_type + empty fields dict"""
        result = normalize_openai_response("invoice", {})

        assert result["doc_type"] == "prebuilt-invoice"
        assert result["fields"] == {}
