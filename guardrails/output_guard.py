"""Output guardrail for the support assistant."""

import re
from urllib.parse import urlparse
from src.support_assistant import mask_output

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
}


def remove_unapproved_links(text):
    def filter_link(match):
        url = match.group(0)
        domain = urlparse(url).hostname or ""

        if domain.lower() in ALLOWED_DOMAINS:
            return url

        return "[LINK_REMOVED]"

    return re.sub(
        r"https?://[^\s<>\"']+",
        filter_link,
        text,
        flags=re.IGNORECASE,
    )


def check_output(text):
    """Mask personal data and remove unapproved links."""
    return remove_unapproved_links(mask_output(text))
