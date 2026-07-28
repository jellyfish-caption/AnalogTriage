# Credential and Anonymity Policy

This review artifact contains no API key, access token, private key, `.env`
file, author name, email address, institution, personal filesystem path, or
private cluster address.

Keep credentials in process-scoped environment variables. Never pass a real
key through a command-line argument, commit it to a file, paste it into an
issue, or place it in a generated log. Before updating the anonymous mirror,
run:

```bash
python scripts/verify_release.py
```

If the gate reports a possible secret or identity path, stop the update and
inspect the named file locally. Do not upload first and redact later.

