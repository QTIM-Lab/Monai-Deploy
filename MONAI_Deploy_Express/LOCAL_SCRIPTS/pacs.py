"""Which Orthanc is the PACS: PACS_URL / PACS_DICOM from the environment or .env (default: practice).

Imported by send.py, results.py and register.py. If the PACS asks for a login, it comes from
PACS_LOGIN=user:pass in the environment, else a hidden prompt; it is never read from or written to a file.
After pacs.connect(), plain urllib calls to PACS_URL carry the login (scoped to that URL only).
"""
import getpass
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
PRACTICE_URL = "http://127.0.0.1:18042"


def env(key, default=None):
    """From the environment, else the last uncommented KEY= line in .env."""
    if key in os.environ:
        return os.environ[key]
    value = default
    for line in ENV_FILE.read_text().splitlines() if ENV_FILE.exists() else []:
        if line.strip().startswith(key + "="):
            value = line.split("=", 1)[1].split("#", 1)[0].strip()
    return value


URL = env("PACS_URL", PRACTICE_URL).rstrip("/")
DICOM = env("PACS_DICOM", "orthanc:4242")
IS_PRACTICE = URL == PRACTICE_URL


def _needs_login():
    try:
        urllib.request.urlopen(URL + "/system", timeout=10).close()
        return False
    except urllib.error.HTTPError as exc:
        return exc.code == 401


def connect():
    """Log in to the PACS if it asks (env PACS_LOGIN or prompt); returns PACS_URL."""
    login = os.environ.get("PACS_LOGIN")
    if not login:
        if not _needs_login():
            return URL
        if not sys.stdin.isatty():
            sys.exit(f"PACS {URL} needs a login: export PACS_LOGIN=user:pass")
        login = getpass.getpass(f"PACS {URL} login (user:pass): ")
    user, _, password = login.partition(":")
    mgr = urllib.request.HTTPPasswordMgrWithPriorAuth()
    mgr.add_password(None, URL, user, password, is_authenticated=True)
    urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPBasicAuthHandler(mgr)))
    try:
        urllib.request.urlopen(URL + "/system", timeout=10).close()
    except urllib.error.HTTPError as exc:
        sys.exit(f"PACS {URL}: login rejected ({exc.code})")
    return URL
