"""Store a secret in Windows Credential Manager under service 'jarvis'.

Called by set-secret.ps1. The secret is read via getpass so it never
appears on a command line or in process arguments.
"""

import getpass
import sys

import keyring


def main():
    if len(sys.argv) != 2:
        print("Usage: _set_secret.py <name>", file=sys.stderr)
        sys.exit(1)

    name = sys.argv[1]
    secret = getpass.getpass(f"Enter secret value for '{name}': ")
    if not secret:
        print("Error: empty secret, nothing stored.", file=sys.stderr)
        sys.exit(1)

    keyring.set_password("jarvis", name, secret)
    print(f"Stored secret: jarvis/{name}")


if __name__ == "__main__":
    main()
