"""
core/security/__init__.py
"""
from core.security.consent_guard import (
    DualFactorBiometricGuard,
    BiometricConsentViolationError,
    BiometricSplicingViolationError,
    DEFAULT_CONSENT_PHRASE,
)

__all__ = [
    "DualFactorBiometricGuard",
    "BiometricConsentViolationError",
    "BiometricSplicingViolationError",
    "DEFAULT_CONSENT_PHRASE",
]
