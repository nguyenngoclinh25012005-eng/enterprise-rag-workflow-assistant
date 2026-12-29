# IT Support & Security Guidelines (SOP-IT-02)

## Account, VPN, and Internal System Access
- New interns and employees receive an internal email account and Git repository access on Day 1 after signing the NDA (Non-Disclosure Agreement).
- Remote access to staging databases and internal servers requires connecting through the corporate WireGuard VPN with Two-Factor Authentication (2FA) enabled.
- Passwords must be at least 12 characters long and rotated every 90 days. Never hardcode API keys, database credentials, or secrets into source code; always use `.env` environment variables.

## IT Incident & Hardware Support SLA
- High-priority incidents (production outage, server unreachable, security breach) have a response SLA of 30 minutes.
- Medium-priority tickets (VPN connection failure, IDE license, database permission request) have a response SLA of 4 working hours.
- Low-priority requests (monitor, keyboard, software installation) are processed within 1 to 2 business days via automated IT support tickets.
