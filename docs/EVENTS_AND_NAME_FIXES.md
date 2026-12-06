# Events and spelling fixes

Two ways the owner can make the forecast more accurate. Both are tested by the weekly
training on the same 16 walk-forward weeks as everything else.

## 1. Events tab (Google Sheet → `sales_events`)

| Date | End date | Shop | Type | Note |
|---|---|---|---|---|
| 2026-12-10 |  | ALL | PROMOTION | Christmas 10% off |
| 2026-09-20 | 2026-09-22 | MARINO | NEW STOCK / LAUNCH | iPhone 18 arrived |
| 2026-11-24 |  | PRIME | BULK ORDER | 40 phones for a company |
| 2026-04-13 | 2026-04-14 | ALL | CLOSED | New Year |

- **Shop** is one shop, or ALL. **End date** is optional.
- **Type**:
  - PROMOTION;
  - NEW STOCK / LAUNCH: also flags the 6 days after;
  - BULK ORDER;
  - CLOSED;
  - OTHER: kept as a note only, and not used by the model.
- Log **future** promotions, launches and closures as soon as you know them. The 03:00
  forecast can only use events that are already in the tab.
- Backfill past events you remember, so the model can learn from them straight away.

**Setup (once):**
1. Run the latest `supabase/schema.sql` in the Supabase SQL editor.
2. In the sheet's Apps Script project, add a file `events.gs` with the content of
   `apps_script/events.gs`.
3. Run `setupEvents`. It creates the tab, with drop-down lists for Shop and Type, and a 30-minute sync.

**How the model uses events:** each shop-day gets 0/1 flags:
`ev_promotion`, `ev_launch`, `ev_launch_recent`, `ev_bulk` and `ev_closed`.

Training fits the model twice, once without and once with the flags, and runs the same
walk-forward test on both. It keeps the flags only if the daily error drops. The result
is logged as `events on the walk-forward test` and stored in `metrics.events_test`.

In that test, a bulk order only counts as known on or after the day it happened, because
nobody knows about a bulk order in advance. Promotions, launches and closures are treated
as planned.

## 2. Spelling fixes (`name_fixes` table)

The weekly items-sold training looks for spellings of Brand/Item, Model, Capacity and
Colour that look alike, for example ADAPTOR → ADAPTER, GALCIER → GLACIER and BUE → BLUE.
It adds each one to `name_fixes` as a suggestion, from the rarer spelling to the more
common one. Names whose **numbers** differ are never suggested, because they are different
products: 20W vs 30W, iPhone 16 vs 17, "2X PACK" vs "PACK".

**To review:**
1. In Supabase, open **Table Editor → name_fixes**.
2. Sort by `wrong_count` and check each row.
3. Tick **apply** when the fix is right. Change `correct_name` first if you want a
   different spelling.
4. Leave a row unticked to ignore it. Training never overwrites your ticks or edits.

Approved fixes are used in the next forecast run. Your sheet is never changed.
