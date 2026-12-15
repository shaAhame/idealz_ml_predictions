# Starting the pipeline on time (Apps Script → GitHub)

GitHub's `schedule:` trigger is "best effort". On this repository, the 03:00 forecast
has started between 11:00 and 17:00 Sri Lanka time, and the Monday 02:00 training has
started up to 12½ hours late. `apps_script/github_trigger.gs` starts the workflow from
the sheet's Apps Script instead, because Apps Script time triggers run within the chosen hour:

| When (Asia/Colombo) | Function | Starts |
|---|---|---|
| Monday 02:00–03:00 | `runWeeklyTraining` | `train-and-forecast` (promote: auto) |
| Tue–Sun 03:00–04:00 | `runDailyForecast` | `forecast-only` |

Each run first calls `syncSales()`, so the newest sheet rows are in Supabase.

GitHub's own schedule stays as a **backup**. Its runs skip themselves (the `plan` job sets
`run=false`) when a `workflow_dispatch` run already succeeded in the last 12 hours.

## Setup (once)

1. **Create the token.** On GitHub, open your profile picture → **Settings** → **Developer settings** →
   **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
   - Name: `idealz pipeline trigger`. Expiration: 1 year (set a calendar reminder to renew).
   - Repository access: **Only select repositories** → `idealz_ml_predictions`.
   - Repository permissions: **Actions → Read and write**. Leave everything else at "No access".
   - Click **Generate token** and copy it. It starts with `github_pat_`.
2. **Store the token.** In the sheet, open **Extensions → Apps Script** → **Project Settings** (gear icon) →
   **Script properties** → **Add script property**:
   - Property: `GITHUB_TOKEN`, value: the token. Click **Save script properties**.
   - Never put the token in the sheet, in code or in a chat.
3. **Add the script.** Back in **Editor**, click **+** → **Script**, name it `github_trigger`, and paste
   `apps_script/github_trigger.gs`. Click **Save**.
4. **Test and install.** Run `testGithubConnection`. The log should say `OK: token can reach workflow
   "ml-pipeline"`. Then run `setupGithubTriggers`.

To check it is working, open **Triggers** (clock icon) in Apps Script and look for
`runWeeklyTraining` and `runDailyForecast`. The next morning, GitHub **Actions → ml-pipeline**
shows a run started by "workflow_dispatch" between 03:00 and 04:00.

**If it fails:**
- `401`: the token expired or was mistyped. Create a new one.
- `403`/`404`: the token is missing **Actions: Read and write**, or was not given this repository.
- Apps Script e-mails you when a trigger fails. The GitHub backup still runs later that day.
