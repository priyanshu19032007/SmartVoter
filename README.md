# SmartVoter

AI-powered civic transparency portal to scan election posters and audit ECI/MyNeta candidate affidavits.

## Keeping the App Awake (Uptime Monitor)

Free plans often put an idle app to sleep. The first visit after sleep can be slow while the app starts and loads the face model. You can send a simple ping every few minutes to keep the app awake.

This app provides a fast check:

- `GET /health` returns `200` and `{"status": "ok", ...}`. It does not load the face model, read the database, or call an outside service.
- `GET /ping` returns the same simple `{"status": "ok", ...}` reply.

Example live URL:

- `https://smartvoter.antideploy.app/health`

### UptimeRobot

1. Create a free account at uptimerobot.com.
2. Click **Add New Monitor**.
3. Set the type to **HTTP(s)**.
4. Paste your live `/health` URL, for example `https://smartvoter.antideploy.app/health`.
5. Set the interval to **5 minutes** (the smallest free interval).
6. Save the monitor. UptimeRobot will ping the URL and keep the app awake.

### cron-job.org

1. Create a free account at cron-job.org.
2. Click **Create cronjob**.
3. Paste your live `/health` URL, for example `https://smartvoter.antideploy.app/health`.
4. Set the schedule to **every 5 minutes** (or every 10 minutes).
5. Save the job. cron-job.org will open the URL on schedule and keep the app awake.

A GitHub Actions workflow in `.github/workflows/keep-alive.yml` also pings `/health` every 10 minutes. Update the URL in that file if your live address changes.

### Optional built-in self-ping

You can also let the app ping itself. This is off by default and you do not need it if you use UptimeRobot or cron-job.org.

- `KEEP_ALIVE_INTERVAL_SECONDS` — seconds between pings. Default `0` means off.
- `KEEP_ALIVE_URL` — your own `/health` URL.

Set both values on the host to turn it on, for example:

```text
KEEP_ALIVE_INTERVAL_SECONDS=300
KEEP_ALIVE_URL=https://smartvoter.antideploy.app/health
```

### Free-plan limits to know

- **Memory (RAM):** the face model uses a lot of memory. A free plan with little memory can still run out of memory during a scan, even with a keep-alive ping.
- **Sleep and cold start:** a ping helps, but it does not stop all sleep. The first scan after a restart can still be slow.
- **Disk storage:** files saved by the server can be lost on redeploy or restart on some free plans. Do not rely on server-saved photos or database writes staying forever.
- **Ping limits:** free monitors have a smallest interval (often 5 minutes). That is enough for most free hosts, which usually sleep after 15 to 30 idle minutes.

