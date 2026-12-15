/**
 * "Find events": scans the sales tabs and suggests past events, so they don't have
 * to be remembered. Everything stays inside this spreadsheet.
 *
 *   findEvents()     -> creates/refreshes the "event_suggestions" tab
 *   addKeptEvents()  -> copies the rows ticked "Keep" into the "events" tab, then syncs
 *
 * What the sales show:
 *   BULK ORDER          one Bill No. with many phones (>= BULK_MIN_DEVICES) or items (>= BULK_MIN_ITEMS)
 *   NEW STOCK / LAUNCH  the first day a device model sells (and it then sells >= LAUNCH_MIN_UNITS in 2 weeks)
 *   CLOSED              a shop with no sales on a day the other shops sold (or no shop sold at all)
 *   PROMOTION           a day far above the usual for that weekday, not explained by a bulk bill
 *                       or a launch (marked "?" and NOT pre-ticked: only you know if it was a promotion)
 *
 * Needs events.gs and sync_to_supabase.gs in the same Apps Script project.
 */

var SUGGEST_SHEET = 'event_suggestions';
var SUGGEST_HEADERS = ['Keep', 'Date', 'End date', 'Shop', 'Type', 'Why', 'Note'];
var BULK_MIN_DEVICES = 5;
var BULK_MIN_ITEMS = 20;
var LAUNCH_MIN_UNITS = 3;
var LAUNCH_WARMUP_DAYS = 30;     // models already selling when the data starts are not "new"
var PROMO_RATIO = 2.5;
var PROMO_MIN_ITEMS = 10;

/** Builds the event_suggestions tab from the sales tabs. */
function findEvents() {
  var cfg = getConfig_();
  var tz = sheetTimeZone_();
  var lines = readSalesLines_(cfg, tz);
  if (!lines.length) throw new Error('No sales rows found in: ' + cfg.sheetNames.join(', '));
  var known = existingEvents_();
  var sugg = suggestEvents_(lines).filter(function (s) {
    return !known[s.date + '|' + s.shop + '|' + s.type];
  });
  writeSuggestions_(sugg);
  var byType = {};
  sugg.forEach(function (s) { byType[s.type] = (byType[s.type] || 0) + 1; });
  console.log('event_suggestions: ' + sugg.length + ' rows ' + JSON.stringify(byType) +
              '. Untick wrong ones (PROMOTION rows start unticked), then run addKeptEvents.');
  return { suggestions: sugg.length, byType: byType };
}

/** Copies the ticked suggestions into the events tab and syncs them. */
function addKeptEvents() {
  var ss = SpreadsheetApp.getActive();
  var sh = ss.getSheetByName(SUGGEST_SHEET);
  if (!sh || sh.getLastRow() < 2) throw new Error('No suggestions yet: run findEvents first.');
  var ev = ss.getSheetByName(EVENTS_SHEET);
  if (!ev) throw new Error('No "events" tab yet: run setupEvents first.');
  var tz = sheetTimeZone_();
  var values = sh.getRange(2, 1, sh.getLastRow() - 1, SUGGEST_HEADERS.length).getValues();
  var known = existingEvents_();
  var add = [], keep = [];
  values.forEach(function (r) {
    var ticked = r[0] === true || String(r[0]).toUpperCase() === 'TRUE';
    if (!ticked) { keep.push(r); return; }
    var date = toIsoDate_(r[1], tz, 'DMY'), end = toIsoDate_(r[2], tz, 'DMY');
    var shop = String(r[3] || 'ALL').trim().toUpperCase(), type = String(r[4] || '').trim().toUpperCase();
    if (!date || EVENT_TYPES.indexOf(type) < 0) { keep.push(r); return; }
    if (!known[date + '|' + shop + '|' + type]) {
      add.push([date, end || '', shop, type, String(r[6] || r[5] || '').slice(0, 500)]);
      known[date + '|' + shop + '|' + type] = true;
    }
  });
  if (add.length) ev.getRange(ev.getLastRow() + 1, 1, add.length, 5).setValues(add);
  // what is left: the unticked rows (so the tab only shows what still needs a decision)
  sh.getRange(2, 1, sh.getLastRow() - 1, SUGGEST_HEADERS.length).clearContent();
  if (keep.length) sh.getRange(2, 1, keep.length, SUGGEST_HEADERS.length).setValues(keep);
  console.log('Added ' + add.length + ' events to the "events" tab; ' + keep.length + ' suggestions left.');
  var synced = add.length ? syncEvents() : null;
  return { added: add.length, left: keep.length, synced: synced };
}

// ----------------------------------------------------------------------------
// Reading and suggesting
// ----------------------------------------------------------------------------

function readSalesLines_(cfg, tz) {
  var out = [];
  cfg.sheetNames.forEach(function (name) {
    var sh = SpreadsheetApp.getActive().getSheetByName(name);
    if (!sh || sh.getLastRow() <= cfg.headerRow) return;
    var lastCol = sh.getLastColumn();
    var headers = sh.getRange(cfg.headerRow, 1, 1, lastCol).getValues()[0];
    var colIndex = resolveColumns_(headers, name);
    var rows = sh.getRange(cfg.headerRow + 1, 1, sh.getLastRow() - cfg.headerRow, lastCol).getValues();
    rows.forEach(function (row) {
      var res = cleanRow_(row, colIndex, tz, cfg.dateOrder);
      if (res.errors.length) return;
      var r = res.record;
      out.push({ date: r.sale_date, shop: r.location, category: r.category || '', bill: r.bill_no || '',
                 item: String(r.item || '').toUpperCase(), model: String(r.model || '').toUpperCase() });
    });
  });
  return out;
}

function isDevice_(category) { return /DEVICE|PHONE|MOBILE/i.test(category); }
function addDays_(iso, n) {
  var d = new Date(iso + 'T00:00:00Z');
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}
function weekday_(iso) { return new Date(iso + 'T00:00:00Z').getUTCDay(); }
var WEEKDAYS_ = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];

/** Pure function (tested): sales lines -> suggestions [{date, end, shop, type, why, keep}]. */
function suggestEvents_(lines) {
  var shopDay = {}, bills = {}, firstSeen = {}, modelUnits = {}, shops = {}, dates = {};
  lines.forEach(function (l) {
    shops[l.shop] = true; dates[l.date] = true;
    var sd = shopDay[l.date + '|' + l.shop] || (shopDay[l.date + '|' + l.shop] = { items: 0, devices: 0 });
    sd.items++;
    var dev = isDevice_(l.category);
    if (dev) sd.devices++;
    if (l.bill) {
      var bk = l.date + '|' + l.shop + '|' + l.bill;
      var b = bills[bk] || (bills[bk] = { date: l.date, shop: l.shop, bill: l.bill, items: 0, devices: 0 });
      b.items++;
      if (dev) b.devices++;
    }
    if (dev && l.model) {
      var mk = (l.item + ' ' + l.model).replace(/[^A-Z0-9]/g, '');
      var f = firstSeen[mk];
      if (!f || l.date < f.date) firstSeen[mk] = { date: l.date, name: l.model, shops: {} };
      (modelUnits[mk] || (modelUnits[mk] = [])).push(l);
    }
  });
  var allDates = Object.keys(dates).sort();
  var start = allDates[0], end = allDates[allDates.length - 1];
  var shopList = Object.keys(shops).sort();
  var out = {};   // date|shop|type -> suggestion (merged reasons)
  function add(date, shop, type, why, keep) {
    var k = date + '|' + shop + '|' + type;
    if (out[k]) { if (out[k].why.indexOf(why) < 0) out[k].why += '; ' + why; return; }
    out[k] = { date: date, end: '', shop: shop, type: type, why: why, keep: keep };
  }

  // BULK ORDER: big bills
  var bulkItems = {};
  Object.keys(bills).forEach(function (k) {
    var b = bills[k];
    if (b.devices >= BULK_MIN_DEVICES || b.items >= BULK_MIN_ITEMS) {
      add(b.date, b.shop, 'BULK ORDER', 'Bill ' + b.bill + ': ' + (b.devices >= BULK_MIN_DEVICES
          ? b.devices + ' phones' : b.items + ' items') + ' on one bill', true);
      bulkItems[b.date + '|' + b.shop] = (bulkItems[b.date + '|' + b.shop] || 0) + b.items;
    }
  });

  // NEW STOCK / LAUNCH: first sale of a device model (not already selling when the data starts)
  var launchDays = {};
  Object.keys(firstSeen).forEach(function (mk) {
    var f = firstSeen[mk];
    if (f.date < addDays_(start, LAUNCH_WARMUP_DAYS)) return;
    var until = addDays_(f.date, 13);
    var early = modelUnits[mk].filter(function (l) { return l.date <= until; });
    if (early.length < LAUNCH_MIN_UNITS) return;      // one-off typos of a model name
    var where = {};
    early.forEach(function (l) { if (l.date <= addDays_(f.date, 6)) where[l.shop] = true; });
    var shop = Object.keys(where).length > 1 ? 'ALL' : Object.keys(where)[0];
    add(f.date, shop, 'NEW STOCK / LAUNCH', 'first ' + f.name + ' sale (' + early.length + ' in 2 weeks)', true);
    launchDays[f.date] = true;
  });

  // CLOSED: shop with no sales on a day others sold (shop active within a week either side)
  var closed = {};   // shop -> [dates]
  for (var d = start; d <= end; d = addDays_(d, 1)) {
    var openShops = shopList.filter(function (s) { return shopDay[d + '|' + s]; });
    if (!openShops.length) { (closed.ALL || (closed.ALL = [])).push(d); continue; }
    shopList.forEach(function (s) {
      if (shopDay[d + '|' + s]) return;
      var before = false, after = false;
      for (var i = 1; i <= 7; i++) {
        if (shopDay[addDays_(d, -i) + '|' + s]) before = true;
        if (shopDay[addDays_(d, i) + '|' + s]) after = true;
      }
      if (before && after) (closed[s] || (closed[s] = [])).push(d);
    });
  }
  Object.keys(closed).forEach(function (s) {
    var ds = closed[s], i = 0;
    while (i < ds.length) {
      var j = i;
      while (j + 1 < ds.length && ds[j + 1] === addDays_(ds[j], 1)) j++;
      var why = s === 'ALL' ? 'no sales at any shop: closed, or sales not entered?'
                            : 'no sales at ' + s + ' while other shops sold';
      add(ds[i], s, 'CLOSED', why + (j > i ? ' (' + (j - i + 1) + ' days)' : ''), s !== 'ALL');
      if (j > i) out[ds[i] + '|' + s + '|CLOSED'].end = ds[j];
      i = j + 1;
    }
  });

  // PROMOTION?: far above the usual for that weekday (median of up to 8 earlier same weekdays)
  Object.keys(shopDay).forEach(function (k) {
    var parts = k.split('|'), d = parts[0], s = parts[1];
    if (launchDays[d]) return;
    var items = shopDay[k].items - (bulkItems[k] || 0);
    var past = [];
    for (var w = 1; w <= 8; w++) {
      var p = shopDay[addDays_(d, -7 * w) + '|' + s];
      if (p) past.push(p.items);
    }
    if (past.length < 4) return;
    past.sort(function (a, b) { return a - b; });
    var usual = past[Math.floor(past.length / 2)];
    if (items >= PROMO_MIN_ITEMS && items >= PROMO_RATIO * Math.max(usual, 1)) {
      add(d, s, 'PROMOTION', '? ' + items + ' items vs usual ' + usual + ' for a ' + WEEKDAYS_[weekday_(d)] +
          ': a promotion, or something else?', false);
    }
  });

  return Object.keys(out).map(function (k) { return out[k]; }).sort(function (a, b) {
    return a.date < b.date ? -1 : a.date > b.date ? 1 : (a.shop < b.shop ? -1 : a.shop > b.shop ? 1 : 0);
  });
}

function existingEvents_() {
  var known = {};
  var ev = SpreadsheetApp.getActive().getSheetByName(EVENTS_SHEET);
  if (!ev || ev.getLastRow() < 2) return known;
  var tz = sheetTimeZone_();
  ev.getRange(2, 1, ev.getLastRow() - 1, 4).getValues().forEach(function (r) {
    var d = null;
    try { d = toIsoDate_(r[0], tz, 'DMY'); } catch (e) { d = null; }
    if (d) known[d + '|' + String(r[2] || 'ALL').trim().toUpperCase() + '|' + String(r[3] || '').trim().toUpperCase()] = true;
  });
  return known;
}

function writeSuggestions_(sugg) {
  var ss = SpreadsheetApp.getActive();
  var sh = ss.getSheetByName(SUGGEST_SHEET) || ss.insertSheet(SUGGEST_SHEET);
  sh.clear();
  sh.getRange(1, 1, 1, SUGGEST_HEADERS.length).setValues([SUGGEST_HEADERS]).setFontWeight('bold');
  sh.setFrozenRows(1);
  if (!sugg.length) return;
  var rows = sugg.map(function (s) { return [s.keep, s.date, s.end, s.shop, s.type, s.why, '']; });
  sh.getRange(2, 1, rows.length, SUGGEST_HEADERS.length).setValues(rows);
  sh.getRange(2, 1, rows.length, 1).insertCheckboxes();
  sh.getRange(2, 2, rows.length, 2).setNumberFormat('yyyy-mm-dd');
  sh.getRange(2, 5, rows.length, 1).setDataValidation(SpreadsheetApp.newDataValidation()
    .requireValueInList(EVENT_TYPES, true).setAllowInvalid(false).build());
  sh.setColumnWidth(6, 420);
  sh.setColumnWidth(7, 240);
}
