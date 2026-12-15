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

### Don't remember past events? Let the sales find them (`apps_script/event_finder.gs`)

Add `event_finder.gs` to the same Apps Script project and run `findEvents`. It reads the
sales tabs and writes an **event_suggestions** tab (Keep, Date, End date, Shop, Type, Why, Note):

| Suggested type | Found from | Pre-ticked |
|---|---|---|
| BULK ORDER | One Bill No. with 5 or more phones, or 20 or more items | yes |
| NEW STOCK / LAUNCH | First day a device model sells (and 3 or more sell within 2 weeks); models already selling in the first 30 days of data are ignored | yes |
| CLOSED (one shop) | No sales at that shop while the other shops sold (the shop sold in the week before and the week after) | yes |
| CLOSED (ALL) | No sales at any shop: closed, or sales not entered? | **no** |
| PROMOTION | 2.5× the usual for that weekday and 10 or more items, not explained by a bulk bill or a launch | **no** |

Untick the wrong rows, tick the right ones, and add a note if you remember what happened.
Then run `addKeptEvents`: the ticked rows are appended to the **events** tab and synced, and
only the undecided rows stay in the suggestions tab. Events that are already logged are never
suggested again. Nothing leaves the spreadsheet except the events you keep.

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

## 3. Name rules (`name_rules` table): "if it contains X, it is always Y"

These are rules for names that should always be grouped together. They are applied
before everything else in the brand, model, storage and colour forecast. The first set
came from the owner on 15 Dec 2026:

| field | contains | replace_with |
|---|---|---|
| colour | DESERT / DESSERT | DESERT TITANIUM |
| colour | MIDNIGHT | MIDNIGHT BLACK |
| item | OEM+LIGHT+1M | APPLE C-C TO LIGHTNING CABLE 1M |
| item | EARPOD, EAR+POD | APPLE EARPODS |
| item | PENCIL+TIP | APPLE PENCIL TIPS TYPE C |
| item | GREEN+4IN1 | GREEN 4 IN 1 PACK |
| item | 20W / 30W / 40W | APPLE 20W / 30W / 40W ADAPTOR |
| item | CASE | BACKCASE |

**How matching works:**
- Spaces and punctuation are ignored, so "EAR PODS" matches EARPOD.
- Words joined by "+" must all appear.
- Numbers must match whole: 20W matches "APPLE 20W" but not "120W CHARGER".
- When several rules match, the lowest `priority` wins.

**To add or change a rule:** open **Supabase → Table Editor → name_rules → Insert row**.
Set `active` to false to switch a rule off. Rules take effect at the next forecast.

**Model names are cleaned automatically.** The brand, storage, colour and region are
removed, so "APPLE IPHONE 17 PRO MAX 256GB - SILVER (ZA/A)" becomes **IPHONE 17 PRO MAX**.
Other examples:
- "I PHONE" → IPHONE, and "PRO MAC" → PRO MAX;
- Samsung short names get GALAXY: "A16" → **GALAXY A16**, and "S24 ULTRA" → **GALAXY S24 ULTRA**;
- the 5G marker is kept.

Storage is cleaned too: region codes and "(EU)" are dropped, and typos like 256GGB and 16/256 are fixed.
