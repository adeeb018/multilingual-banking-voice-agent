"""Masking rules from slide 15. Applied in code, never left to the model."""


def mask_account(account_no: str) -> str:
    return "XXXXXX" + account_no[-4:]


def mask_mobile(mobile_no: str) -> str:
    return mobile_no[:2] + "X" * (len(mobile_no) - 4) + mobile_no[-2:]
