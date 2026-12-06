/**
 * Events tab -> Supabase `sales_events`, so the forecast knows WHY a day is unusual.
 *
 * One row per event:
 *   Date | End date | Shop | Type | Note
 *   2026-12-10 |  | ALL | PROMOTION | Christmas 10% off
 *   2026-09-20 | 2026-09-22 | MARINO | NEW STOCK / LAUNCH | iPhone 18 arrived
 *   2026-11-24 |  | PRIME | BULK ORDER | 40 phones for a company
 *
 *   * Shop: one shop, or ALL for every shop.
 *   * End date: optional, for events that last several days.
 *   * Log FUTURE events too (planned promotions, expected stock): the forecast can
 *     only use an event for a day that is already in this tab when it runs (03:00).
 *
 * Setup (once): add this file to the same Apps Script project as the sales sync,
 * then run `setupEvents`. It creates the tab with drop-down lists and a 30-minute
 * trigger. The tab is copied in full on every run (edits and deletions included).
 */

var EVENTS_SHEET = 'events';
var EVENT_HEADERS = ['Date', 'End date', 'Shop', 'Type', 'Note'];
var EVENT_TYPES = ['PROMOTION', 'NEW STOCK / LAUNCH', 'BULK ORDER', 'CLOSED', 'OTHER'];
var EVENT_ROWS = 1000;  // rows that get the drop-down lists

/** Creates/updates the events tab (headers, drop-downs, date format) and its trigger. */
function setupEvents() {
  var ss = SpreadsheetApp.getActive();
  var sh = ss.getSheetByName(EVENTS_SHEET) || ss.insertSheet(EVENTS_SHEET);
  if (sh.getLastRow() === 0) {
    sh.getRange(1, 1, 1, EVENT_HEADERS.length).setValues([EVENT_HEADERS]).setFontWeight('bold');
    sh.setFrozenRows(1);
  }
  var shops = ['ALL'].concat(knownShops_());
  sh.getRange(2, 1, EVENT_ROWS, 2).setNumberFormat('yyyy-mm-dd')
    .setDataValidation(SpreadsheetApp.newDataValidation().requireDate()
      .setHelpText('A date, for example 2026-12-24').setAllowInvalid(false).build());
  sh.getRange(2, 3, EVENT_ROWS, 1).setDataValidation(SpreadsheetApp.newDataValidation()
    .requireValueInList(shops, true).setHelpText('One shop, or ALL').setAllowInvalid(false).build());
  sh.getRange(2, 4, EVENT_ROWS, 1).setDataValidation(SpreadsheetApp.newDataValidation()
    .requireValueInList(EVENT_TYPES, true).setAllowInvalid(false).build());
  sh.setColumnWidth(5, 320);

  ScriptApp.getProjectTriggers().forEach(function (t) {
    if (t.getHandlerFunction() === 'syncEvents') ScriptApp.deleteTrigger(t);
  });
  ScriptApp.newTrigger('syncEvents').timeBased().everyMinutes(30).create();
  console.log('Events tab ready (shops: ' + shops.join(', ') + '); syncEvents runs every 30 minutes.');
  return syncEvents();
}

/** Copies the whole events tab to Supabase (replaces what was there). */
function syncEvents() {
  var sh = SpreadsheetApp.getActive().getSheetByName(EVENTS_SHEET);
  if (!sh) { console.log('No "events" tab yet: run setupEvents first.'); return null; }
  var cfg = getConfig_();
  var parsed = readEvents_(sh, sheetTimeZone_(), cfg.dateOrder);
  var res = request_(cfg, 'post', '/rest/v1/rpc/replace_events', { p_rows: parsed.rows }, {});
  var summary = { events: Number(res.getContentText() || parsed.rows.length), skipped: parsed.errors.length,
                  errors: parsed.errors.slice(0, 20) };
  console.log('Events synced: ' + JSON.stringify(summary));
  return summary;
}

/** Valid rows as {event_date, end_date, location, event_type, note}; problems listed with row numbers. */
function readEvents_(sh, tz, dateOrder) {
  var lastRow = sh.getLastRow(), lastCol = Math.max(sh.getLastColumn(), EVENT_HEADERS.length);
  var out = { rows: [], errors: [] };
  if (lastRow < 2) return out;
  var values = sh.getRange(1, 1, lastRow, lastCol).getValues();
  var idx = {};
  values[0].forEach(function (h, i) { idx[normHeader_(h)] = i; });
  ['date', 'shop', 'type'].forEach(function (h) {
    if (idx[h] === undefined) throw new Error('events tab is missing the "' + h + '" column (row 1).');
  });
  for (var r = 1; r < values.length; r++) {
    var row = values[r];
    var cell = function (h) { return idx[h] === undefined ? '' : row[idx[h]]; };
    if ([cell('date'), cell('end date'), cell('shop'), cell('type'), cell('note')].every(function (v) {
      return v === '' || v === null;
    })) continue;
    try {
      var start = toIsoDate_(cell('date'), tz, dateOrder);
      if (!start) throw new Error('Date is empty');
      var end = toIsoDate_(cell('end date'), tz, dateOrder);
      if (end && end < start) throw new Error('End date is before Date');
      var type = String(cell('type') || '').trim().toUpperCase();
      if (EVENT_TYPES.indexOf(type) < 0) throw new Error('Type must be one of ' + EVENT_TYPES.join(', '));
      var shop = String(cell('shop') || '').replace(/\s+/g, ' ').trim().toUpperCase() || 'ALL';
      out.rows.push({ event_date: start, end_date: end, location: shop, event_type: type,
                      note: String(cell('note') || '').slice(0, 500) });
    } catch (e) {
      out.errors.push('row ' + (r + 1) + ': ' + e.message);
    }
  }
  return out;
}

/** Shop names from the Location column of the synced sales tabs. */
function knownShops_() {
  var cfg = getConfig_();
  var seen = {};
  cfg.sheetNames.forEach(function (name) {
    var sh = SpreadsheetApp.getActive().getSheetByName(name);
    if (!sh || sh.getLastRow() <= cfg.headerRow) return;
    var headers = sh.getRange(cfg.headerRow, 1, 1, sh.getLastColumn()).getValues()[0].map(normHeader_);
    var col = headers.indexOf('location');
    if (col < 0) return;
    sh.getRange(cfg.headerRow + 1, col + 1, sh.getLastRow() - cfg.headerRow, 1).getValues().forEach(function (v) {
      var s = String(v[0] || '').replace(/\s+/g, ' ').trim().toUpperCase();
      if (s) seen[s] = true;
    });
  });
  return Object.keys(seen).sort();
}
