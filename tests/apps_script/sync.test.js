/**
 * Node harness for apps_script/sync_to_supabase.gs.
 * Runs the real .gs file in a VM with in-memory fakes for SpreadsheetApp,
 * UrlFetchApp (a tiny PostgREST emulator), Utilities, etc.
 *   node tests/apps_script/sync.test.js
 */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const crypto = require('crypto');
const assert = require('assert');

// ---------- fake spreadsheet ----------
class FakeRange {
  constructor(sheet, r, c, nr, nc) { Object.assign(this, { sheet, r, c, nr, nc }); }
  getValues() {
    const out = [];
    for (let i = 0; i < this.nr; i++) {
      const row = this.sheet.data[this.r - 1 + i] || [];
      const vals = [];
      for (let j = 0; j < this.nc; j++) { const v = row[this.c - 1 + j]; vals.push(v === undefined ? '' : v); }
      out.push(vals);
    }
    return out;
  }
  setValues(vals) {
    for (let i = 0; i < this.nr; i++) {
      const ri = this.r - 1 + i;
      this.sheet.data[ri] = this.sheet.data[ri] || [];
      for (let j = 0; j < this.nc; j++) this.sheet.data[ri][this.c - 1 + j] = vals[i][j];
    }
    this.sheet.writes++;
    return this;
  }
  setValue(v) { return this.setValues([[v]]); }
  clearContent() { return this.setValues(Array.from({ length: this.nr }, () => Array(this.nc).fill(''))); }
  clearContents() { return this.clearContent(); }
  setFontWeight() { return this; }
  setNumberFormat(f) { this.sheet.formats.push([this.r, this.c, this.nr, this.nc, f]); return this; }
  setDataValidation(rule) { this.sheet.validations.push([this.c, rule]); return this; }
  insertCheckboxes() { this.sheet.checkboxes = [this.r, this.nr]; return this; }
}
class FakeSheet {
  constructor(name, data) { this.name = name; this.data = data; this.maxCols = 26; this.writes = 0; this.hidden = []; this.formats = []; this.validations = []; }
  clear() { this.data = []; }
  setFrozenRows() {}
  setColumnWidth() {}
  getName() { return this.name; }
  getLastRow() { let n = 0; this.data.forEach((r, i) => { if (r && r.some(v => v !== '' && v !== undefined && v !== null)) n = i + 1; }); return n; }
  getLastColumn() { let n = 0; this.data.forEach(r => { (r || []).forEach((v, j) => { if (v !== '' && v !== undefined && v !== null) n = Math.max(n, j + 1); }); }); return n; }
  getMaxColumns() { return this.maxCols; }
  insertColumnsAfter(_, k) { this.maxCols += k; }
  hideColumns(c) { this.hidden.push(c); }
  getRange(r, c, nr = 1, nc = 1) { return new FakeRange(this, r, c, nr, nc); }
  clearContents() { this.data = []; }
  appendRow(row) { this.data[this.getLastRow()] = row.slice(); }
  deleteRows(start, k) { this.data.splice(start - 1, k); }
}
class FakeSpreadsheet {
  constructor() { this.sheets = {}; }
  getSheetByName(n) { return this.sheets[n] || null; }
  insertSheet(n) { return (this.sheets[n] = new FakeSheet(n, [])); }
  getSpreadsheetTimeZone() { return 'Asia/Colombo'; }
}

// ---------- fake PostgREST ----------
class FakeSupabase {
  constructor() { this.tx = new Map(); this.seen = []; this.calls = []; this.failNext = []; }
  handle(url, opts) {
    const u = new URL(url);
    const body = opts.payload ? JSON.parse(opts.payload) : null;
    this.calls.push({ method: opts.method, path: u.pathname, query: u.search, headers: opts.headers, body });
    if (this.failNext.length) { const code = this.failNext.shift(); return resp(code, '{"message":"injected"}'); }
    if (!opts.headers.apikey) return resp(401, 'no apikey');
    if (u.pathname === '/rest/v1/sales_transactions' && opts.method === 'post') {
      assert.strictEqual(u.searchParams.get('on_conflict'), 'row_id');
      assert.match(opts.headers.Prefer, /resolution=merge-duplicates/);
      const keys = JSON.stringify(Object.keys(body[0]).sort());
      for (const rec of body) {
        assert.strictEqual(JSON.stringify(Object.keys(rec).sort()), keys, 'PostgREST requires identical keys in a bulk insert');
        const prev = this.tx.get(rec.row_id);
        this.tx.set(rec.row_id, Object.assign({}, prev, rec));
      }
      return resp(201, '');
    }
    if (u.pathname === '/rest/v1/sales_transactions' && opts.method === 'get') return resp(200, '[]');
    if (u.pathname === '/rest/v1/rpc/replace_events') {
      assert.ok(Array.isArray(body.p_rows), 'p_rows must be an array');
      this.events = body.p_rows;
      return resp(200, String(body.p_rows.length));
    }
    if (u.pathname === '/rest/v1/sync_seen_rows') { this.seen.push(...body); return resp(201, ''); }
    if (u.pathname === '/rest/v1/rpc/finalize_sales_sync') {
      const ids = new Set(this.seen.filter(s => s.run_id === body.p_run_id).map(s => s.row_id));
      let deleted = 0;
      for (const [id, rec] of this.tx) if (!ids.has(id) && !rec.deleted_at) { rec.deleted_at = 'now'; deleted++; }
      return resp(200, JSON.stringify({ soft_deleted: deleted, seen: ids.size }));
    }
    return resp(404, 'not found ' + u.pathname);
  }
}
function resp(code, text) { return { getResponseCode: () => code, getContentText: () => text }; }

// ---------- sandbox ----------
function makeContext(ss, db, props) {
  const logs = [];
  const fmt = (d, tz) => new Intl.DateTimeFormat('en-CA', { timeZone: tz, year: 'numeric', month: '2-digit', day: '2-digit' }).format(d);
  const ctx = {
    console: { log: m => logs.push(m), warn: m => logs.push('WARN ' + m), error: m => logs.push('ERR ' + m) },
    SpreadsheetApp: {
      getActive: () => ss, flush: () => {}, getUi: () => ({}),
      newDataValidation: () => {
        const rule = {};
        const b = {
          requireDate: () => { rule.date = true; return b; },
          requireValueInList: (list) => { rule.list = list; return b; },
          setHelpText: () => b, setAllowInvalid: (v) => { rule.allowInvalid = v; return b; }, build: () => rule,
        };
        return b;
      },
    },
    PropertiesService: { getScriptProperties: () => ({ getProperty: k => { ctx.__propReads = (ctx.__propReads || 0) + 1; return k in props ? props[k] : null; } }) },
    Session: { getScriptTimeZone: () => (props.__scriptTz === undefined ? 'Asia/Colombo' : props.__scriptTz) },
    LockService: { getScriptLock: () => ({ tryLock: () => true, releaseLock: () => {} }) },
    __db: db,
    UrlFetchApp: {
      fetch: (url, opts) => (url.startsWith('https://api.github.com/') ? ctx.__github(url, opts) : db.handle(url, opts)),
    },
    __githubCalls: [],
    __githubStatus: 204,
    __github(url, opts) {
      ctx.__githubCalls.push({ url, method: opts.method, headers: opts.headers, body: opts.payload ? JSON.parse(opts.payload) : null });
      const code = typeof ctx.__githubStatus === 'function' ? ctx.__githubStatus(url, opts) : ctx.__githubStatus;
      const body = url.includes('/dispatches') ? '' : JSON.stringify({ name: 'ml-pipeline', state: 'active' });
      return { getResponseCode: () => code, getContentText: () => (code < 300 ? body : '{"message":"Bad credentials"}') };
    },
    ScriptApp: {
      WeekDay: { MONDAY: 'MONDAY' },
      __triggers: [],
      getProjectTriggers() { return this.__triggers; },
      deleteTrigger(t) { this.__triggers = this.__triggers.filter((x) => x !== t); },
      newTrigger(fn) {
        const self = this; const t = { getHandlerFunction: () => fn };
        const chain = { timeBased: () => chain, everyMinutes: (m) => { t.minutes = m; return chain; },
                        everyDays: (n) => { t.everyDays = n; return chain; }, onWeekDay: (w) => { t.weekDay = w; return chain; },
                        atHour: (h) => { t.hour = h; return chain; }, create: () => { self.__triggers.push(t); return t; } };
        return chain;
      },
    },
    Utilities: {
      getUuid: () => crypto.randomUUID(),
      sleep: () => {},
      formatDate: (d, tz, pattern) => {
        if (typeof tz !== 'string' || !tz) throw new Error('Invalid argument: timeZone. Should be of type: String');
        if (pattern === 'yyyy') return String(d.getUTCFullYear());
        if (pattern === 'u') { const wd = new Date(d.getTime() + 330 * 60000).getUTCDay(); return String(wd === 0 ? 7 : wd); }
        assert.strictEqual(pattern, 'yyyy-MM-dd'); return fmt(d, tz);
      },
      computeDigest: (_alg, s) => Array.from(crypto.createHash('sha256').update(s, 'utf8').digest()).map(b => (b > 127 ? b - 256 : b)),
      DigestAlgorithm: { SHA_256: 'SHA_256' },
      Charset: { UTF_8: 'UTF_8' },
    },
    Date, Math, JSON, Number, String, Object, Array, Error, isFinite, isNaN, parseInt, parseFloat, RegExp,
  };
  vm.createContext(ctx);
  for (const f of ['sync_to_supabase.gs', 'history_import.gs', 'events.gs', 'github_trigger.gs', 'event_finder.gs']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../../apps_script', f), 'utf8'), ctx);
  }
  ctx.__logs = logs;
  return ctx;
}

const HEADER = ['Date', 'Location', 'Category', 'Bill No.', 'IMEI', 'Brand/Item', 'Model', 'Capacity', 'Colour', 'Sales Rep', 'Revenue', 'Cost', 'Profit'];
const d = (y, m, dd) => new Date(Date.UTC(y, m - 1, dd, 0, 0, 0) - 330 * 60000); // midnight Asia/Colombo
function sampleRows() {
  return [
    [d(2026, 7, 1), 'ISEVEN', 'ACCESSORIES', 1604, '', 'GREEN 4 IN 1', '', '', '', 'AADHIL', 10000, 7500, 2500],
    [d(2026, 7, 1), 'ISEVEN', 'ACCESSORIES', 1604, '', 'BACKCASE', '', '', '', 'AADHIL', 3000, 2000, 1000],
    [d(2026, 7, 1), 'ISEVEN', 'ACCESSORIES', 1607, '', 'TEMPERED', '', '', '', 'AADHIL', 1000, 150, 850],
    [d(2026, 7, 1), 'ISEVEN', 'ACCESSORIES', 1607, '', 'BACKCASE', '', '', '', 'AADHIL', 1000, 500, 500],
    [d(2026, 7, 1), 'ISEVEN', 'ACCESSORIES', 1608, '', 'ASPOR * A315 10000mah 22.5W POWER BANK', '', '', '', 'AADHIL', 7000, 6500, 500],
    [d(2026, 7, 1), 'iseven ', 'Phones', '1609', 356789012345678, 'APPLE', 'IPHONE 15', '128GB', 'BLACK', 'ABDULLAH', '2,45,000', '2,30,000', 15000],
    ['01/07/2026', 'ISEVEN', 'ACCESSORIES', 1601, '', 'GREEN STEVE', '', '', '', 'ABDULLAH', 'Rs. 5,000', 3000, 2000],
    [d(2026, 7, 1), 'ISEVEN', 'ACCESSORIES', 1603, '', 'CABLE 2M - APPLE', '', '', '', 'ABDULLAH', 10000, 6500, 3500],
  ];
}

let passed = 0;
function test(name, fn) { fn(); passed++; console.log('ok -', name); }

// ---------- tests ----------
test('pure cleaners', () => {
  const ctx = makeContext(new FakeSpreadsheet(), new FakeSupabase(), {});
  assert.strictEqual(ctx.toNumber_('2,45,000'), 245000);
  assert.strictEqual(ctx.toNumber_('Rs. 5,000.50'), 5000.5);
  assert.strictEqual(ctx.toNumber_('(1,000)'), -1000);
  assert.strictEqual(ctx.toNumber_(''), null);
  assert.throws(() => ctx.toNumber_('abc'));
  assert.strictEqual(ctx.toIsoDate_('01/07/2026', 'Asia/Colombo', 'DMY'), '2026-07-01');
  assert.strictEqual(ctx.toIsoDate_('07/01/2026', 'Asia/Colombo', 'MDY'), '2026-07-01');
  assert.strictEqual(ctx.toIsoDate_('2026-07-01', 'Asia/Colombo', 'DMY'), '2026-07-01');
  assert.strictEqual(ctx.toIsoDate_(d(2026, 7, 1), 'Asia/Colombo', 'DMY'), '2026-07-01');
  assert.strictEqual(ctx.toIsoDate_(46204, 'Asia/Colombo', 'DMY'), '2026-07-01'); // sheet serial
  assert.throws(() => ctx.toIsoDate_('31/02/2026', 'Asia/Colombo', 'DMY'), /impossible/);
  assert.throws(() => ctx.toIsoDate_('1999-01-01', 'Asia/Colombo', 'DMY'), /outside/);
  assert.strictEqual(ctx.toText_(356789012345678), '356789012345678');
  assert.strictEqual(ctx.toText_('  iseven  ', true), 'ISEVEN');
  assert.strictEqual(ctx.normHeader_('Bill No.'), 'bill no');
});

test('first sync inserts all rows, assigns ids, cleans values', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co/', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_abc' });
  const s = ctx.syncSales();
  assert.strictEqual(s.status, 'ok');
  assert.strictEqual(db.tx.size, 8);
  const phone = [...db.tx.values()].find(r => r.bill_no === '1609');
  assert.strictEqual(phone.location, 'ISEVEN');
  assert.strictEqual(phone.category, 'PHONES');
  assert.strictEqual(phone.revenue, 245000);
  assert.strictEqual(phone.imei, '356789012345678');
  assert.strictEqual(phone.sale_date, '2026-07-01');
  assert.ok(!('profit' in phone), 'profit is generated in DB, never sent');
  const call = db.calls.find(c => c.method === 'post');
  assert.strictEqual(call.headers.apikey, 'sb_secret_abc');
  assert.ok(!call.headers.Authorization, 'sb_secret keys must not be sent as Bearer');
  const sheet = ss.sheets.Sales;
  assert.strictEqual(sheet.data[0][13], '_row_id'); assert.strictEqual(sheet.data[0][14], '_sync_hash');
  assert.ok(sheet.data.slice(1).every(r => /^[0-9a-f-]{36}$/.test(r[13]) && /^[0-9a-f]{64}$/.test(r[14])));
  assert.deepStrictEqual(sheet.hidden.sort(), [14, 15]);
});

test('re-run is idempotent and sends nothing; edits send only the changed row', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'eyJlegacy' });
  ctx.syncSales();
  const ids1 = ss.sheets.Sales.data.slice(1).map(r => r[13]);
  const posts = () => db.calls.filter(c => c.method === 'post' && c.path.endsWith('sales_transactions')).length;
  const before = posts();
  const s2 = ctx.syncSales();
  assert.strictEqual(posts(), before, 'no upsert when nothing changed');
  assert.strictEqual(s2.sheets[0].unchanged, 8);
  assert.deepStrictEqual(ss.sheets.Sales.data.slice(1).map(r => r[13]), ids1, 'ids are stable');
  assert.strictEqual(db.calls[0].headers.Authorization, 'Bearer eyJlegacy', 'legacy JWT also goes in Authorization');
  ss.sheets.Sales.data[3][10] = 1200; // edit revenue of row 3
  const s3 = ctx.syncSales();
  assert.strictEqual(s3.sheets[0].upserted, 1);
  assert.strictEqual(db.tx.size, 8);
  assert.strictEqual(db.tx.get(ids1[2]).revenue, 1200);
});

test('sorting the sheet keeps ids attached to their rows', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  ctx.syncSales();
  const body = ss.sheets.Sales.data.slice(1).reverse();
  ss.sheets.Sales.data = [ss.sheets.Sales.data[0], ...body];
  const s = ctx.syncSales();
  assert.strictEqual(s.sheets[0].upserted, 0);
  assert.strictEqual(db.tx.size, 8);
});

test('copy-pasted row gets a fresh id instead of overwriting the original', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  ctx.syncSales();
  ss.sheets.Sales.data.push(ss.sheets.Sales.data[1].slice()); // duplicate incl. hidden id + hash
  const s = ctx.syncSales();
  assert.strictEqual(s.sheets[0].idsAssigned, 1);
  assert.strictEqual(db.tx.size, 9);
});

test('invalid rows are reported, not sent; header order does not matter', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  const order = [10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12];
  const rows = sampleRows();
  rows[1][10] = 'abc';       // bad revenue
  rows[2][3] = '';           // missing bill no -> still VALID (optional)
  rows[3][2] = '';           // missing category
  rows.push(['', '', '', '', '', '', '', '', '', '', '', '', '']); // blank row ignored
  ss.sheets.Sales = new FakeSheet('Sales', [order.map(i => HEADER[i]), ...rows.map(r => order.map(i => r[i]))]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  const s = ctx.syncSales();
  assert.strictEqual(s.sheets[0].invalid, 2);
  assert.strictEqual(db.tx.size, 6);
  const errs = ss.sheets._sync_errors.data.slice(1).map(r => r[2]).sort();
  assert.deepStrictEqual(errs, ['category', 'revenue']);
  assert.ok([...db.tx.values()].some(r => r.bill_no === null), 'row without bill no is synced');
});

test('missing required header fails loudly', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.map(h => (h === 'Revenue' ? 'Rev' : h)), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  assert.throws(() => ctx.syncSales(), /missing required header\(s\): Revenue/);
  assert.strictEqual(ss.sheets._sync_log.data[1][3], 'error');
});

test('retries 503/429 then succeeds; 400 fails fast', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  db.failNext = [503, 429];
  assert.strictEqual(ctx.syncSales().status, 'ok');
  assert.strictEqual(db.tx.size, 8);
  ss.sheets.Sales.data[1][10] = 1;
  db.failNext = [400];
  const n = db.calls.length;
  assert.throws(() => ctx.syncSales(), /HTTP 400/);
  assert.strictEqual(db.calls.length - n, 1, 'no retry on 400');
});

test('reconcile soft-deletes rows removed from the sheet', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  ctx.syncSales();
  const removedId = ss.sheets.Sales.data[2][13];
  ss.sheets.Sales.data.splice(2, 1);
  const s = ctx.reconcileSales();
  assert.match(s.message, /"soft_deleted":1/);
  assert.strictEqual(db.tx.get(removedId).deleted_at, 'now');
  assert.strictEqual([...db.tx.values()].filter(r => !r.deleted_at).length, 7);
});

test('multiple tabs via SHEET_NAMES', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Jul = new FakeSheet('Jul', [HEADER.slice(), ...sampleRows().slice(0, 4)]);
  ss.sheets.Aug = new FakeSheet('Aug', [HEADER.slice(), ...sampleRows().slice(4)]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x', SHEET_NAMES: 'Jul, Aug' });
  ctx.syncSales();
  assert.strictEqual(db.tx.size, 8);
  assert.deepStrictEqual([...new Set([...db.tx.values()].map(r => r.source_sheet))].sort(), ['Aug', 'Jul']);
});

test('real date cells work when the spreadsheet time zone is missing', () => {
  for (const sheetTz of [undefined, '', null]) {
    const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
    ss.getSpreadsheetTimeZone = () => sheetTz;
    ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
    const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
    const s = ctx.syncSales();
    assert.strictEqual(s.sheets[0].invalid, 0, 'no date errors');
    assert.ok([...db.tx.values()].every(r => r.sale_date === '2026-07-01'));
  }
  // both sources broken -> Asia/Colombo
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.getSpreadsheetTimeZone = () => undefined;
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x', __scriptTz: '' });
  assert.strictEqual(ctx.sheetTimeZone_(), 'Asia/Colombo');
  assert.strictEqual(ctx.syncSales().sheets[0].invalid, 0);
});

// ---------- history import (history_import.gs) ----------
const RAW_HEADER = ['DATE', 'LOCATION', 'CATEGORY', 'BILL NO', 'IMEI', 'BRAND', 'Clean Brand', 'MODEL', 'Clean Model',
  'CAPACITY', 'Clean Capacity', 'COLOUR', 'Clean Color', 'VARIANT', 'SALES Rep.', 'Clean Sales Rep', 'CASH', 'SAMPATH',
  'AMANA', 'BANK', 'SEYLAN', 'COMMERCIAL', 'AMEX', 'WEB', 'TOTAL', 'REMARKS', 'SOURCE'];
function rawRow(date, cat, brand, total, pay) {
  const p = Object.assign({ CASH: total }, pay || {});
  const payCols = ['CASH', 'SAMPATH', 'AMANA', 'BANK', 'SEYLAN', 'COMMERCIAL', 'AMEX', 'WEB'].map(k => p[k] || 0);
  return [date, 'ISEVEN', cat, '', 356789012345678, brand.toUpperCase(), brand, 'IPHONE 16', 'Iphone 16', '128GB', '128Gb',
    'BLACK', 'Black', '', 'IMRAN', 'Imran', ...payCols, total, '', 'old master'];
}
function historyFixture() {
  const ss = new FakeSpreadsheet();
  ss.sheets.profit = new FakeSheet('profit', [HEADER.slice(), ...sampleRows().map(r => { r = r.slice(); r[0] = d(2026, 7, 1); return r; })]);
  ss.sheets.excel_raw = new FakeSheet('excel_raw', [RAW_HEADER.slice(),
    rawRow('8-19-2025', 'DEVICE', 'Apple', 115000),
    rawRow('8-5-2025', 'DEVICE', 'Apple', 1000),                         // before start (5 Aug), NOT 8 May
    rawRow('9-8-2025', 'ACCESSORIES', 'Tempered', '1,000.00'),           // 8 September, not 9 August
    rawRow(d(2026, 1, 15), 'accessories ', 'Case', 3500, { CASH: 0, SEYLAN: 3500 }),
    rawRow('6-30-2026', 'DEVICE', 'Samsung', 36000, { CASH: 30000 }),   // payments 30000 != 36000
    rawRow('12-1-2025', 'DEVICE', 'Apple', 0),
    rawRow('7-1-2026', 'DEVICE', 'Apple', 245000),                       // overlap: already in live tab
    rawRow('13-45-2025', 'DEVICE', 'Apple', 5),                          // invalid date
    rawRow('', '', '', ''),                                              // blank
  ]);
  ss.sheets.excel_raw.data[9] = Array(RAW_HEADER.length).fill('');
  return ss;
}

test('buildHistory converts month-day-year Excel rows into the live format', () => {
  const ss = historyFixture(); const db = new FakeSupabase();
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x', SHEET_NAMES: 'profit' });
  const st = ctx.buildHistory();
  assert.strictEqual(st.kept, 5); assert.strictEqual(st.overlap, 1); assert.strictEqual(st.beforeStart, 1);
  assert.strictEqual(st.invalid, 1); assert.strictEqual(st.zero, 1); assert.strictEqual(st.payMismatch, 1);
  const h = ss.sheets.history.data;
  assert.deepStrictEqual(h[0], ['Date', 'Location', 'Category', 'Bill No.', 'IMEI', 'Brand/Item', 'Model', 'Capacity', 'Colour', 'Sales Rep', 'Revenue', 'Cost']);
  assert.deepStrictEqual(h.slice(1).map(r => r[0]), ['2025-08-19', '2025-09-08', '2026-01-15', '2026-06-30', '2025-12-01']);
  assert.strictEqual(h[1][5], 'Apple'); assert.strictEqual(h[1][6], 'Iphone 16'); assert.strictEqual(h[1][9], 'Imran');
  assert.strictEqual(h[1][4], '356789012345678'); assert.strictEqual(h[3][2], 'ACCESSORIES'); assert.strictEqual(h[2][10], 1000);
  assert.strictEqual(h[1][11], '', 'no cost in Excel -> blank');
  assert.ok(ss.sheets.history.formats.some(f => f[1] === 1 && f[4] === '@'), 'date column stored as text');
  const check = ss.sheets.history_check.data.map(r => r.join('|')).join('\n');
  assert.match(check, /2026-07\|245000\|/, 'overlap month compared with the live tab');
  assert.match(check, /ISEVEN \| DEVICE\|3\|/);
  assert.match(check, /bad date/);
});

test('history tab syncs with correct dates and never double counts the overlap', () => {
  const ss = historyFixture(); const db = new FakeSupabase();
  const props = { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x', SHEET_NAMES: 'profit, history' };
  const ctx = makeContext(ss, db, props);
  ctx.buildHistory();
  const s = ctx.syncSales();
  assert.strictEqual(s.sheets.find(x => x.sheet === 'history').invalid, 0);
  const hist = [...db.tx.values()].filter(r => r.source_sheet === 'history');
  assert.strictEqual(hist.length, 5);
  assert.deepStrictEqual(hist.map(r => r.sale_date).sort(), ['2025-08-19', '2025-09-08', '2025-12-01', '2026-01-15', '2026-06-30']);
  assert.ok(hist.every(r => r.sale_date < '2026-07-01'));
  assert.strictEqual(hist.find(r => r.sale_date === '2026-01-15').category, 'ACCESSORIES');
  assert.strictEqual(hist[0].cost, null);
  assert.strictEqual(ctx.syncSales().sheets.find(x => x.sheet === 'history').upserted, 0, 'idempotent');
});

test('buildHistory can be re-run until synced, then refuses', () => {
  const ss = historyFixture(); const db = new FakeSupabase();
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x', SHEET_NAMES: 'profit, history' });
  ctx.buildHistory();
  assert.strictEqual(ctx.buildHistory().kept, 5, 'unsynced history tab (e.g. after a timeout) can be rebuilt');
  ctx.syncSales();
  assert.throws(() => ctx.buildHistory(), /double-count/);
});

test('buildHistory reads script settings a constant number of times, not per row', () => {
  const ss = historyFixture();
  const many = [];
  for (let i = 0; i < 3000; i++) many.push(sampleRows()[i % 8].map((v, j) => (j === 0 ? d(2026, 7, 1 + (i % 28)) : v)));
  ss.sheets.profit = new FakeSheet('profit', [HEADER.slice(), ...many]);
  const ctx = makeContext(ss, new FakeSupabase(), { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x', SHEET_NAMES: 'profit' });
  ctx.__propReads = 0;
  ctx.buildHistory();
  assert.ok(ctx.__propReads < 50, `PropertiesService read ${ctx.__propReads} times`);
});

test('buildHistory explains missing columns', () => {
  const ss = historyFixture();
  ss.sheets.excel_raw.data[0] = ss.sheets.excel_raw.data[0].map(h => (h === 'TOTAL' ? 'GRAND' : h));
  const ctx = makeContext(ss, new FakeSupabase(), { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  assert.throws(() => ctx.buildHistory(), /Could not find column\(s\) for: Revenue. Headers found/);
});

test('setupEvents builds the tab with drop-downs, one trigger, and syncs it', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  const first = ctx.setupEvents();
  ctx.setupEvents();                                                   // re-running keeps ONE trigger
  const ev = ss.sheets.events;
  assert.deepStrictEqual(ev.data[0], ['Date', 'End date', 'Shop', 'Type', 'Note']);
  const shopRule = ev.validations.find(([c]) => c === 3)[1];
  assert.strictEqual(shopRule.list[0], 'ALL');
  assert.ok(shopRule.list.length > 1, 'shops come from the sales tab');
  assert.deepStrictEqual([...ev.validations.find(([c]) => c === 4)[1].list],
                         ['PROMOTION', 'NEW STOCK / LAUNCH', 'BULK ORDER', 'CLOSED', 'OTHER']);
  assert.strictEqual(ctx.ScriptApp.__triggers.filter((t) => t.getHandlerFunction() === 'syncEvents').length, 1);
  assert.strictEqual(first.events, 0);
  assert.strictEqual(db.events.length, 0);
});

test('syncEvents sends valid rows and reports bad ones by row number', () => {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.events = new FakeSheet('events', [
    ['Date', 'End date', 'Shop', 'Type', 'Note'],
    [d(2026, 12, 10), '', 'all', 'promotion', 'Christmas 10% off'],
    ['2026-09-20', '22/09/2026', ' marino ', 'NEW STOCK / LAUNCH', 'iPhone 18 arrived'],
    ['', '', '', '', ''],
    [d(2026, 11, 24), d(2026, 11, 20), 'PRIME', 'BULK ORDER', 'end before start'],
    [d(2026, 11, 25), '', 'PRIME', 'SALE', 'unknown type'],
    ['', '', 'PRIME', 'CLOSED', 'no date'],
  ]);
  const ctx = makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x' });
  const res = ctx.syncEvents();
  assert.deepStrictEqual(JSON.parse(JSON.stringify(db.events)), [
    { event_date: '2026-12-10', end_date: null, location: 'ALL', event_type: 'PROMOTION', note: 'Christmas 10% off' },
    { event_date: '2026-09-20', end_date: '2026-09-22', location: 'MARINO', event_type: 'NEW STOCK / LAUNCH', note: 'iPhone 18 arrived' },
  ]);
  assert.strictEqual(res.events, 2);
  assert.strictEqual(res.skipped, 3);
  assert.match(res.errors.join(' | '), /row 5: End date is before Date \| row 6: Type must be one of .* \| row 7: Date is empty/);
});

function ghCtx(extraProps = {}) {
  const ss = new FakeSpreadsheet(); const db = new FakeSupabase();
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...sampleRows()]);
  return makeContext(ss, db, { SUPABASE_URL: 'https://x.supabase.co', SUPABASE_SERVICE_ROLE_KEY: 'sb_secret_x',
                               GITHUB_TOKEN: 'github_pat_test', ...extraProps });
}

test('github triggers: Monday 02:00 training, daily 03:00 forecast, no duplicates', () => {
  const ctx = ghCtx();
  ctx.setupGithubTriggers();
  ctx.setupGithubTriggers();
  const t = ctx.ScriptApp.__triggers;
  assert.deepStrictEqual(t.map((x) => [x.getHandlerFunction(), x.weekDay || null, x.everyDays || null, x.hour]),
                         [['runWeeklyTraining', 'MONDAY', null, 2], ['runDailyForecast', null, 1, 3]]);
  assert.throws(() => ghCtx({ GITHUB_TOKEN: '' }).setupGithubTriggers(), /GITHUB_TOKEN is missing/);
});

test('github: weekly run syncs first, then starts train-and-forecast with the token', () => {
  const ctx = ghCtx();
  const res = ctx.runWeeklyTraining();
  assert.strictEqual(res.started, 'train-and-forecast');
  const [call] = ctx.__githubCalls;
  assert.strictEqual(call.url, 'https://api.github.com/repos/shaAhame/idealz_ml_predictions/actions/workflows/ml_pipeline.yml/dispatches');
  assert.strictEqual(call.method, 'post');
  assert.strictEqual(call.headers.Authorization, 'Bearer github_pat_test');
  assert.deepStrictEqual(call.body, { ref: 'main', inputs: { task: 'train-and-forecast', promote: 'auto' } });
  assert.ok(ctx.__logs.some((l) => /Started ml_pipeline.yml \(train-and-forecast\)/.test(l)));
});

test('github: daily run is forecast-only and skips Mondays', () => {
  const RealDate = Date;
  const at = (iso) => { const fixed = new RealDate(iso); return class extends RealDate { constructor(...a) { super(...(a.length ? a : [fixed])); } }; };
  let ctx = ghCtx(); ctx.Date = at('2026-12-15T21:40:00Z');           // Wed 03:10 Colombo
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../../apps_script/github_trigger.gs'), 'utf8'), ctx);
  assert.strictEqual(ctx.runDailyForecast().started, 'forecast-only');
  assert.strictEqual(ctx.__githubCalls[0].body.inputs.task, 'forecast-only');
  ctx = ghCtx(); ctx.Date = at('2026-12-13T21:40:00Z');               // Mon 03:10 Colombo
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../../apps_script/github_trigger.gs'), 'utf8'), ctx);
  assert.strictEqual(ctx.runDailyForecast(), null);
  assert.strictEqual(ctx.__githubCalls.length, 0);
});

test('github: clear errors for a bad token, retries on 5xx', () => {
  let ctx = ghCtx(); ctx.__githubStatus = 401;
  assert.throws(() => ctx.runWeeklyTraining(), /refused the token \(401\)/);
  ctx = ghCtx(); ctx.__githubStatus = 404;
  assert.throws(() => ctx.testGithubConnection(), /Actions: Read and write/);
  ctx = ghCtx(); let n = 0; ctx.__githubStatus = () => (++n < 3 ? 502 : 204);
  assert.strictEqual(ctx.runWeeklyTraining().started, 'train-and-forecast');
  assert.strictEqual(n, 3);
  ctx = ghCtx();
  assert.deepStrictEqual({ ...ctx.testGithubConnection() }, { name: 'ml-pipeline', state: 'active' });
});

// ---------- event finder ----------
function isoAdd(iso, n) { const x = new Date(iso + 'T00:00:00Z'); x.setUTCDate(x.getUTCDate() + n); return x.toISOString().slice(0, 10); }
function finderLines() {
  const lines = [];
  for (let i = 0; i < 120; i++) {
    const day = isoAdd('2026-01-01', i);
    if (day === '2026-04-01' || day === '2026-04-02') continue;             // nobody sold: closed or not entered
    for (const shop of ['MARINO', 'PRIME']) {
      if (shop === 'PRIME' && day === '2026-03-25') continue;              // PRIME closed that day
      const extra = shop === 'MARINO' && day === '2026-04-10' ? 30 : 0;    // a promotion-like spike
      for (let k = 0; k < 6 + extra; k++) lines.push({ date: day, shop, category: 'ACCESSORIES', bill: `${day}-${shop}-${k}`, item: 'TEMPERED', model: '' });
      lines.push({ date: day, shop, category: 'DEVICE', bill: `${day}-${shop}-D`, item: 'APPLE', model: 'IPHONE 15' });
      if (day >= '2026-03-20' && i % 2 === 0) lines.push({ date: day, shop, category: 'DEVICE', bill: `${day}-${shop}-N`, item: 'APPLE', model: 'IPHONE 17' });
    }
  }
  for (let k = 0; k < 6; k++) lines.push({ date: '2026-03-10', shop: 'MARINO', category: 'DEVICE', bill: 'B77', item: 'APPLE', model: 'IPHONE 15' });
  lines.push({ date: '2026-03-11', shop: 'PRIME', category: 'DEVICE', bill: 'X1', item: 'APPLE', model: 'IPHOPNE 17' });  // one-off typo
  return lines;
}

test('event finder: bulk bills, launches, closures and spikes from sales alone', () => {
  const ctx = ghCtx();
  const s = ctx.suggestEvents_(finderLines()).map((x) => ({ ...x }));
  const pick = (type) => s.filter((x) => x.type === type);
  assert.deepStrictEqual(pick('BULK ORDER').map((x) => [x.date, x.shop, x.keep]), [['2026-03-10', 'MARINO', true]]);
  assert.match(pick('BULK ORDER')[0].why, /Bill B77: 6 phones on one bill/);
  const launch = pick('NEW STOCK / LAUNCH');
  assert.deepStrictEqual(launch.map((x) => [x.date, x.shop]), [['2026-03-20', 'ALL']]);       // the typo is not a launch
  assert.match(launch[0].why, /first IPHONE 17 sale/);
  const closed = pick('CLOSED');
  assert.deepStrictEqual(closed.map((x) => [x.date, x.end, x.shop, x.keep]),
                         [['2026-03-25', '', 'PRIME', true], ['2026-04-01', '2026-04-02', 'ALL', false]]);
  const promo = pick('PROMOTION');
  assert.deepStrictEqual(promo.map((x) => [x.date, x.shop, x.keep]), [['2026-04-10', 'MARINO', false]]);
  assert.match(promo[0].why, /^\? \d+ items vs usual \d+ for a Friday/);
});

test('event finder: tab with checkboxes, then ticked rows go to the events tab and sync', () => {
  const ctx = ghCtx();
  const ss = ctx.SpreadsheetApp.getActive();
  const rows = finderLines().map((l) => {
    const [y, m, dd] = l.date.split('-').map(Number);
    return [d(y, m, dd), l.shop, l.category, l.bill, '', l.item, l.model, '', '', 'X', 1000, 500, 500];
  });
  ss.sheets.Sales = new FakeSheet('Sales', [HEADER.slice(), ...rows]);
  ctx.setupEvents();
  const ev = ss.sheets.events;
  ev.data[1] = ['2026-03-10', '', 'MARINO', 'BULK ORDER', 'already logged'];          // not suggested again
  const res = ctx.findEvents();
  const sug = ss.sheets.event_suggestions;
  assert.deepStrictEqual([...sug.data[0]], ['Keep', 'Date', 'End date', 'Shop', 'Type', 'Why', 'Note']);
  assert.ok(sug.checkboxes && sug.checkboxes[0] === 2);
  assert.ok(!sug.data.some((r) => r[4] === 'BULK ORDER'), 'logged event not suggested again');
  assert.strictEqual(res.suggestions, sug.getLastRow() - 1);
  const before = sug.getLastRow() - 1;
  const ticked = sug.data.slice(1).filter((r) => r[0] === true).length;
  sug.data[sug.data.findIndex((r) => r[4] === 'PROMOTION')][6] = 'Christmas sale';   // owner adds a note
  sug.data[sug.data.findIndex((r) => r[4] === 'PROMOTION')][0] = true;               // and ticks the spike
  const out = ctx.addKeptEvents();
  assert.strictEqual(out.added, ticked + 1);
  assert.strictEqual(out.left, before - ticked - 1);
  const evRows = ev.data.slice(1).filter((r) => r && r[0]);
  assert.ok(evRows.some((r) => r[3] === 'PROMOTION' && r[4] === 'Christmas sale'));
  assert.ok(evRows.some((r) => r[3] === 'NEW STOCK / LAUNCH' && r[2] === 'ALL'));
  assert.ok(ctx.__db.events.length >= out.added, 'synced to Supabase');
});

console.log(`\n${passed} Apps Script tests passed`);
