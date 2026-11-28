"""Store a secret in Windows Credential Manager under service 'jarvis'.

Called by set-secret.ps1. The secret is read via getpass so it never
appears on a command line or in process arguments.
"""

import getpass
import sys

import keyring


def secret_problem(secret):
    """Why this doesn't look like a real secret, or None. Never echoes the secret."""
    if not secret:
        return "empty secret."
    if any(ord(c) < 32 or ord(c) == 127 for c in secret):
        return "it contains control characters (Ctrl+V doesn't paste here; right-click instead)."
    if len(secret) < 16:
        return f"only {len(secret)} characters; API keys are much longer."
    return None


def main():
    if len(sys.argv) != 2:
        print("Usage: _set_secret.py <name>", file=sys.stderr)
        sys.exit(1)

    name = sys.argv[1]
    print("Paste with RIGHT-CLICK. In the classic console, Ctrl+V is typed as a")
    print("control character instead of pasting. Nothing shows while you paste.")
    secret = getpass.getpass(f"Enter secret value for '{name}': ").strip()
    problem = secret_problem(secret)
    if problem:
        print(f"Error: {problem} Nothing stored.", file=sys.stderr)
        sys.exit(1)

    keyring.set_password("jarvis", name, secret)
    print(f"Stored secret: jarvis/{name}")


if __name__ == "__main__":
    main()
