"""List hosted models for the API key in this terminal."""

import os
import sys

from adaption import APIConnectionError, APIStatusError, Adaption


def main():
    key = os.getenv("ADAPTION_API_KEY", "")
    if len(key.strip()) <= 1 or key.strip("* ") == "":
        return "The key is missing or incomplete. Paste the full API key into this terminal."
    if not key.isascii() or any(char.isspace() for char in key):
        return "The key contains whitespace or non-ASCII characters. Copy the original key again."

    try:
        with Adaption(max_retries=0, timeout=20) as client:
            models = client.models.list(type="hosted").data
    except APIStatusError as error:
        response = error.response
        detail = response.text.strip().replace(key, "[redacted]") or "(empty response body)"
        print(f"HTTP {response.status_code}. Detail: {detail[:600]}")
        request_id = response.headers.get("x-request-id")
        if request_id:
            print("Request ID:", request_id.replace(key, "[redacted]"))
        return 1
    except APIConnectionError:
        return "Connection failed or timed out before an HTTP response arrived."
    print("Hosted models:", len(models))
    for model in models:
        print(model.id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
