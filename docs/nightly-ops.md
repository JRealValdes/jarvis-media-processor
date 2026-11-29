# Nightly ops: enable / disable light vs heavy

The nightly system has **two independent processes**:

| Process | Command | Soft flag |
|---------|---------|-----------|
| **Heavy** (overnight) | `jmp nightly tick` via OS scheduler | `JMP_NIGHTLY_PIPELINE_ENABLED` |
| **Light** (review UI) | `jmp nightly serve` always-on | `JMP_NIGHTLY_UI_ENABLED` |

You can pause overnight encoding while still accepting/rejecting demos, or stop the UI without removing the timer.

## Soft flags (config)

```bash
# Pause overnight only
JMP_NIGHTLY_PIPELINE_ENABLED=false

# Pause review UI only
JMP_NIGHTLY_UI_ENABLED=false
```

`jmp nightly tick` / `serve` exit cleanly when their soft flag is false.

## systemd (Linux NAS / VM)

`jmp-nightly-ui.service` (light):

```ini
[Unit]
Description=JMP Nightly Review UI
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/jmp
Environment=JMP_NIGHTLY_UI_HOST=0.0.0.0
Environment=JMP_NIGHTLY_UI_PORT=8787
ExecStart=/usr/bin/uv run jmp nightly serve
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

`jmp-nightly.service` + `jmp-nightly.timer` (heavy):

```ini
# jmp-nightly.service
[Unit]
Description=JMP Nightly library optimize tick
After=network.target

[Service]
Type=oneshot
WorkingDirectory=/opt/jmp
Environment=JMP_NIGHTLY_MOVIES_DIR=/data/movies
ExecStart=/usr/bin/uv run jmp nightly tick
```

```ini
# jmp-nightly.timer
[Unit]
Description=Run JMP nightly tick at soft window start

[Timer]
OnCalendar=*-*-* 02:30:00
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
# Disable overnight only
sudo systemctl disable --now jmp-nightly.timer

# Disable UI only
sudo systemctl disable --now jmp-nightly-ui.service

# Re-enable
sudo systemctl enable --now jmp-nightly.timer
sudo systemctl enable --now jmp-nightly-ui.service
```

## Docker Compose sketch

```yaml
services:
  jmp-ui:
    image: jmp:local
    command: ["uv", "run", "jmp", "nightly", "serve", "--host", "0.0.0.0"]
    ports: ["8787:8787"]
    volumes:
      - /data/movies:/data/movies:ro
      - jmp-state:/var/jmp
    environment:
      JMP_WORK_DIR: /var/jmp
      JMP_NIGHTLY_MOVIES_DIR: /data/movies
      JMP_NIGHTLY_UI_HOST: 0.0.0.0

  jmp-nightly:
    image: jmp:local
    profiles: ["nightly"]
    command: ["uv", "run", "jmp", "nightly", "tick"]
    volumes:
      - /data/movies:/data/movies:ro
      - jmp-state:/var/jmp
    environment:
      JMP_WORK_DIR: /var/jmp
      JMP_NIGHTLY_MOVIES_DIR: /data/movies
```

Run UI always; invoke the `nightly` profile from the host cron / Compose cron sidecar.

```bash
docker compose up -d jmp-ui
docker compose --profile nightly run --rm jmp-nightly
```

## Windows Task Scheduler

- **Heavy:** daily trigger 02:30 → `uv run jmp nightly tick` (Start in: repo root).
- **Light:** at logon / startup → `uv run jmp nightly serve`.
- Disable either task independently in Task Scheduler.

## Checklist

- [ ] Soft flags documented in `.env`
- [ ] UI reachable on LAN when enabled
- [ ] Timer/cron only starts ticks; soft FINISH still applies inside the tick
- [ ] Disabling heavy does not drop pending proposals in the UI
