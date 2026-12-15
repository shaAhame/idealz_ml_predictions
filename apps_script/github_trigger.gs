/**
 * On-time start of the GitHub forecast pipeline from Google Apps Script.
 *
 * GitHub's own schedule can start hours late or skip a day. Apps Script time
 * triggers run within the chosen hour, so this file starts the "ml-pipeline"
 * workflow itself:
 *   Monday   02:00-03:00  train-and-forecast  (weekly retrain, then forecast)
 *   Tue-Sun  03:00-04:00  forecast-only       (daily refresh)
 * The times use the script's time zone (Asia/Colombo in appsscript.json).
 * Before starting, it runs syncSales() so the newest sheet rows are in Supabase.
 * GitHub's schedule stays as a backup; the pipeline skips its own scheduled run
 * when one of these runs already succeeded in the last 12 hours.
 *
 * Setup (once):
 *   1. GitHub > Settings > Developer settings > Fine-grained tokens > Generate new token
 *      - Repository access: Only select repositories > idealz_ml_predictions
 *      - Permissions > Repository > Actions: Read and write (nothing else)
 *   2. Apps Script > Project Settings > Script properties > Add:
 *        GITHUB_TOKEN = the token   (never paste it into the sheet or a chat)
 *      Optional: GITHUB_REPO (default shaAhame/idealz_ml_predictions),
 *                GITHUB_WORKFLOW (default ml_pipeline.yml), GITHUB_REF (default main)
 *   3. Run testGithubConnection, then setupGithubTriggers.
 */

var GH_DEFAULT_REPO = 'shaAhame/idealz_ml_predictions';
var GH_DEFAULT_WORKFLOW = 'ml_pipeline.yml';

/** Creates the two triggers (removes older copies first). */
function setupGithubTriggers() {
  ghConfig_();  // fail early if the token is missing
  ScriptApp.getProjectTriggers().forEach(function (t) {
    var fn = t.getHandlerFunction();
    if (fn === 'runWeeklyTraining' || fn === 'runDailyForecast') ScriptApp.deleteTrigger(t);
  });
  ScriptApp.newTrigger('runWeeklyTraining').timeBased().onWeekDay(ScriptApp.WeekDay.MONDAY).atHour(2).create();
  ScriptApp.newTrigger('runDailyForecast').timeBased().everyDays(1).atHour(3).create();
  console.log('Triggers ready: weekly training Monday 02:00-03:00, daily forecast 03:00-04:00 (' +
              Session.getScriptTimeZone() + ').');
}

/** Checks the token can see the workflow (does not start anything). */
function testGithubConnection() {
  var c = ghConfig_();
  var res = ghFetch_(c, 'get', '/repos/' + c.repo + '/actions/workflows/' + c.workflow, null);
  var wf = JSON.parse(res.getContentText());
  console.log('OK: token can reach workflow "' + wf.name + '" (state: ' + wf.state + ') in ' + c.repo + '.');
  return { name: wf.name, state: wf.state };
}

/** Monday: retrain both models, then forecast. */
function runWeeklyTraining() {
  return startPipeline_('train-and-forecast');
}

/** Every day except Monday (the Monday run already forecasts). */
function runDailyForecast() {
  var day = Utilities.formatDate(new Date(), Session.getScriptTimeZone(), 'u');  // 1 = Monday
  if (day === '1') { console.log('Monday: the weekly run already makes the forecast.'); return null; }
  return startPipeline_('forecast-only');
}

function startPipeline_(task) {
  var c = ghConfig_();
  try {
    syncSales();                     // newest sheet rows first (it has its own lock)
  } catch (e) {
    console.warn('syncSales before the pipeline failed (starting anyway): ' + e.message);
  }
  ghFetch_(c, 'post', '/repos/' + c.repo + '/actions/workflows/' + c.workflow + '/dispatches',
           { ref: c.ref, inputs: { task: task, promote: 'auto' } });
  console.log('Started ' + c.workflow + ' (' + task + ') on ' + c.repo + '@' + c.ref + '.');
  return { started: task };
}

function ghConfig_() {
  var p = PropertiesService.getScriptProperties();
  var token = p.getProperty('GITHUB_TOKEN') || '';
  if (!token) throw new Error('Script property GITHUB_TOKEN is missing (see the setup notes at the top of this file).');
  return {
    token: token,
    repo: p.getProperty('GITHUB_REPO') || GH_DEFAULT_REPO,
    workflow: p.getProperty('GITHUB_WORKFLOW') || GH_DEFAULT_WORKFLOW,
    ref: p.getProperty('GITHUB_REF') || 'main'
  };
}

/** GitHub REST call with retries on 5xx / rate limits. Throws with a readable message otherwise. */
function ghFetch_(c, method, path, body) {
  var opts = {
    method: method,
    muteHttpExceptions: true,
    headers: {
      Authorization: 'Bearer ' + c.token,
      Accept: 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28'
    }
  };
  if (body) { opts.contentType = 'application/json'; opts.payload = JSON.stringify(body); }
  var last = null;
  for (var attempt = 0; attempt < 4; attempt++) {
    var res = UrlFetchApp.fetch('https://api.github.com' + path, opts);
    var code = res.getResponseCode();
    if (code >= 200 && code < 300) return res;
    last = code + ' ' + String(res.getContentText()).slice(0, 300);
    if (code === 401) throw new Error('GitHub refused the token (401). Check GITHUB_TOKEN is current. ' + last);
    if (code === 403 || code === 404) {
      throw new Error('GitHub ' + code + ': the token needs "Actions: Read and write" on ' + c.repo +
                      ' (fine-grained token, only this repository). ' + last);
    }
    if (code !== 429 && code < 500) throw new Error('GitHub error ' + last);
    Utilities.sleep(Math.pow(2, attempt) * 1000);
  }
  throw new Error('GitHub did not answer after retries: ' + last);
}
