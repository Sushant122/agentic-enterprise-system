# Login and Account Access Issues

Two-factor code delivery failures have previously been traced to SMS
provider throttling during traffic spikes. Account lockouts are
sometimes triggered by the fraud-detection system's false positives on
new-device logins. Prior resolution: offer an email-based 2FA fallback,
and add a manual unlock path via support for confirmed false-positive
lockouts.
