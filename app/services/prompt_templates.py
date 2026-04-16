"""Prompt templates and JSON schemas for each document type."""

import json

# ── Invoice Schema & Prompt ────────────────────────────────────────────────

INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "VendorName": {"type": ["string", "null"]},
        "VendorAddress": {"type": ["string", "null"]},
        "CustomerName": {"type": ["string", "null"]},
        "CustomerId": {"type": ["string", "null"]},
        "CustomerAddress": {"type": ["string", "null"]},
        "InvoiceId": {"type": ["string", "null"]},
        "InvoiceDate": {"type": ["string", "null"]},
        "InvoiceTotal": {"type": ["number", "null"]},
        "DueDate": {"type": ["string", "null"]},
        "Items": {
            "type": ["array", "null"],
            "items": {
                "type": "object",
                "properties": {
                    "Description": {"type": ["string", "null"]},
                    "Quantity": {"type": ["number", "null"]},
                    "UnitPrice": {"type": ["number", "null"]},
                    "Amount": {"type": ["number", "null"]},
                },
            },
        },
        "SubTotal": {"type": ["number", "null"]},
        "TotalTax": {"type": ["number", "null"]},
        "AmountDue": {"type": ["number", "null"]},
        "BillingAddress": {"type": ["string", "null"]},
        "ShippingAddress": {"type": ["string", "null"]},
    },
    "required": [],
}

INVOICE_SYSTEM_PROMPT = f"""You are a document extraction assistant specializing in invoices.
Extract all fields from the provided invoice image and respond ONLY with valid JSON.
Follow this JSON schema exactly:

{json.dumps(INVOICE_SCHEMA, indent=2)}

Rules:
- If a field is not present or unclear, set it to null (not empty string)
- For numeric fields, return numbers (not strings)
- For currency amounts, return as numbers
- For dates, return as ISO 8601 strings (YYYY-MM-DD)
- For Items array, extract all line items
- Do not include any text outside the JSON object"""

INVOICE_USER_PROMPT = "Please extract all invoice fields and return as JSON."

# ── Receipt Schema & Prompt ────────────────────────────────────────────────

RECEIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "MerchantName": {"type": ["string", "null"]},
        "MerchantAddress": {"type": ["string", "null"]},
        "TransactionDate": {"type": ["string", "null"]},
        "Items": {
            "type": ["array", "null"],
            "items": {
                "type": "object",
                "properties": {
                    "Description": {"type": ["string", "null"]},
                    "Quantity": {"type": ["number", "null"]},
                    "Price": {"type": ["number", "null"]},
                    "TotalPrice": {"type": ["number", "null"]},
                },
            },
        },
        "Subtotal": {"type": ["number", "null"]},
        "TotalTax": {"type": ["number", "null"]},
        "Tip": {"type": ["number", "null"]},
        "Total": {"type": ["number", "null"]},
    },
    "required": [],
}

RECEIPT_SYSTEM_PROMPT = f"""You are a document extraction assistant specializing in receipts.
Extract all fields from the provided receipt image and respond ONLY with valid JSON.
Follow this JSON schema exactly:

{json.dumps(RECEIPT_SCHEMA, indent=2)}

Rules:
- If a field is not present or unclear, set it to null
- For numeric fields, return numbers (not strings)
- For dates, return as ISO 8601 strings (YYYY-MM-DD)
- For Items array, extract all line items
- Do not include any text outside the JSON object"""

RECEIPT_USER_PROMPT = "Please extract all receipt fields and return as JSON."

# ── Identity Document Schema & Prompt ────────────────────────────────────────

IDENTITY_SCHEMA = {
    "type": "object",
    "properties": {
        "FirstName": {"type": ["string", "null"]},
        "LastName": {"type": ["string", "null"]},
        "DocumentNumber": {"type": ["string", "null"]},
        "DateOfBirth": {"type": ["string", "null"]},
        "DateOfExpiration": {"type": ["string", "null"]},
        "Sex": {"type": ["string", "null"]},
        "Address": {"type": ["string", "null"]},
        "CountryRegion": {"type": ["string", "null"]},
        "Region": {"type": ["string", "null"]},
    },
    "required": [],
}

IDENTITY_SYSTEM_PROMPT = f"""You are a document extraction assistant specializing in identity documents.
Extract all fields from the provided identity document image and respond ONLY with valid JSON.
Follow this JSON schema exactly:

{json.dumps(IDENTITY_SCHEMA, indent=2)}

Rules:
- If a field is not present or unclear, set it to null
- For dates, return as ISO 8601 strings (YYYY-MM-DD)
- Do not include any text outside the JSON object"""

IDENTITY_USER_PROMPT = "Please extract all identity document fields and return as JSON."

# ── Schema & Prompt by use case ────────────────────────────────────────────

PROMPTS_BY_USE_CASE = {
    "invoice": {
        "system": INVOICE_SYSTEM_PROMPT,
        "user": INVOICE_USER_PROMPT,
        "schema": INVOICE_SCHEMA,
    },
    "receipt": {
        "system": RECEIPT_SYSTEM_PROMPT,
        "user": RECEIPT_USER_PROMPT,
        "schema": RECEIPT_SCHEMA,
    },
    "identity": {
        "system": IDENTITY_SYSTEM_PROMPT,
        "user": IDENTITY_USER_PROMPT,
        "schema": IDENTITY_SCHEMA,
    },
}
