---
name: timeboxed-work
description: >-
  Work a user task for a duration or until a local clock time, maximizing
  progress and stopping before the deadline with the current unit finished.
  Use when the user asks to work for X time, until X hour, "trabaja X tiempo",
  "hasta las HH:MM", or otherwise time-boxes a task.
---

# Time-boxed work

Advance the given task as far as possible. **Stop before the deadline.** Finish
the unit already in progress; do not start the next one.

## When

Use this skill when the user gives a task **and** a time box:

- Duration: `2h`, `90 min`, `1h30m`, `trabaja 45 minutos`
- Clock: `until 21:30`, `hasta las 21:30`, `hasta las 9pm`
- Both: the earlier limit wins

If the task is clear, start immediately. If a blocking question remains, ask it
**before** starting. Do not burn the window waiting on an unanswered question.

## Clock

Use **local** system time. Recompute remaining time with the helper; do not
guess from memory.

```bash
uv run python .cursor/skills/timeboxed-work/scripts/deadline.py --for 90m
uv run python .cursor/skills/timeboxed-work/scripts/deadline.py --until 21:30
uv run python .cursor/skills/timeboxed-work/scripts/deadline.py --for 2h --until 21:30
```

Reuse the returned `deadline` on later checks:

```bash
uv run python .cursor/skills/timeboxed-work/scripts/deadline.py \
  --deadline "<ISO from first call>" --estimate 600 --typical-unit 900
```

- Default wrap-up buffer: **5 minutes** (`buffer_seconds`).
- `can_start` is true only when usable time covers the next unit estimate.
- `prefer_serial` is true when fewer than two typical units still fit.
- If `--until` already passed today, the helper errors: ask whether they meant
  tomorrow. Do not assume.

Record at start: task, deadline, first unit plan. Check the clock **before**
starting every new unit (batch or single item).

## Unit of work

A **unit** is the smallest chunk that should finish cleanly:

- One batch, when the task is naturally batched
- One item, when near the deadline or when items vary a lot in duration
- One in-flight job that would be unsafe to abandon (copy, encode, mux, upload)

Estimate the next unit from recent elapsed times. If there is no history, use a
conservative estimate and prefer a smaller unit.

## Planning rules

1. Maximize completed units inside the window.
2. Never start a unit unless `can_start` is true for that estimate.
3. If a unit is already running, finish it when aborting would leave a corrupt
   or half-written deliverable. Otherwise wrap up.
4. Early in the window, batches are fine.
5. When `prefer_serial` is true, switch to **one item at a time** so the last
   completed item still fits.
6. If usable time is gone (`stop_starting_new_work`), do not start anything new.
   Write the stop summary even if a little buffer remains.
7. Do not keep working after the deadline.

## Doubts and pending pool

If the underlying task has a doubt/skip policy, follow it.

Default when an item is ambiguous (quality, identity, conflicting copies, or
anything that would normally make you stop and ask):

1. Record the doubt in one or two sentences.
2. Park the item in a **pending** pool for the user to review later.
3. Continue with the **next** independent item.
4. Do not skip the rest of the task because one item needs a human decision.

If the **whole** task is blocked (missing path, disk unplugged, required
decision), stop and ask. Do not idle until the deadline.

## Stop summary

When the window ends, or when no further unit fits, report:

- Deadline and actual stop time
- Completed units / items
- Pending pool (item + doubt)
- What remains untouched
- Suggested next step

Then stop. Wait for the user before starting more work.

## Examples

**Duration**

> Work on the issue checklist for 90 minutes.

Start now, check remaining time before each checklist item, stop with the
current item finished.

**Clock, batches then serial**

> Hasta las 21:30, avanza el backlog.

Work in batches while several items still fit. Near 21:30, switch to one item
at a time. If a title raises a doubt, park it as pending and continue. Do not
start another title or batch that would cross 21:30.

**Needs a question first**

> Work until 20:00.

Ask which task to advance. After they answer, start the clock from that moment
unless they already named the deadline as wall-clock 20:00 — then the deadline
stays 20:00.
