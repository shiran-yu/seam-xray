"""Exception types shared by seam-xray modules."""

from __future__ import annotations


class SeamXrayError(Exception):
    """Base class for all seam-xray errors."""


class PackError(SeamXrayError):
    """A repository stack could not be packed."""


class SavantError(SeamXrayError):
    """The Savant backend failed or returned an unusable response."""


class VerificationError(SeamXrayError):
    """A verification report could not be produced or loaded."""


class ReportError(SeamXrayError):
    """The dashboard could not be rendered."""
