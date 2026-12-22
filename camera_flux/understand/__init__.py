"""Optional step: ask a vision model what happens in the video and what the user wants.

Nothing is sent unless :func:`ask` is called. Before calling it, the caller shows the user the
provider (``provider.label``, ``provider.destination``) and the sheets, and gets their consent.
"""

from camera_flux.understand.plan import (
    Contact,
    Plan,
    anchor,
    ask,
    plan_from_dict,
    plan_to_dict,
)
from camera_flux.understand.providers import PROVIDERS, Provider, ProviderError, get_provider
from camera_flux.understand.sheets import make_sheets

__all__ = [
    "PROVIDERS",
    "Contact",
    "Plan",
    "Provider",
    "ProviderError",
    "anchor",
    "ask",
    "get_provider",
    "make_sheets",
    "plan_from_dict",
    "plan_to_dict",
]
