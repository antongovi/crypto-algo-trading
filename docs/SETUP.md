# Switching on paper trading

About 20 minutes, once. Afterwards it runs by itself every hour. No exchange account, API key or
money is involved.

## 1. Create the Telegram bot

1. In Telegram, open a chat with **@BotFather** (blue tick) and send `/newbot`.
2. Choose a name, then a username ending in `bot`. BotFather replies with a **token** like
   `123456789:AAE…`. Treat it like a password: whoever has it controls the bot.
3. Open the chat with your new bot and send it any message. A bot can't write to you first.
4. Get your **chat id**. In a terminal, paste the token when asked (it stays out of your history):

   *Terminal* means the Mac app, or **Terminal → New Terminal** in VS Code. Paste the line, press
   Enter, then paste the token and press Enter again (nothing shows while you paste).

   ```sh
   read -rs "TOKEN?Token: "; curl -s "https://api.telegram.org/bot$TOKEN/getUpdates" | python3 -m json.tool | grep -A1 '"chat"'
   ```

   The number after `"id"` is your chat id. If nothing appears, send the bot another message and
   try again.
5. Test it. Your phone should buzz:

   ```sh
   CHAT=your-chat-id
   curl -s "https://api.telegram.org/bot$TOKEN/sendMessage" -d chat_id=$CHAT -d text="It works"
   ```

## 2. Put the code on GitHub

**Public or private?** Public is simplest: hourly runs and the dashboard website are free. But
anyone can then see the code, strategies and paper results. A private repo also works, but has a
limited monthly allowance of free run time (roughly 2,000 minutes; this uses about half to
three quarters), and the dashboard website may need a paid plan. Nothing secret is stored in the
repo either way. Before real money, it moves to private hosting.

1. On GitHub, under **Settings → Emails**, tick **Keep my email addresses private** and copy the
   `…@users.noreply.github.com` address shown there. Every commit carries an email address, and in
   a public repo everyone can read it.
2. In the project folder, with that address:

   ```sh
   git config user.name "your-github-username"
   git config user.email "…@users.noreply.github.com"
   git add -A
   git status          # check: no .env, no data/
   git commit -m "Paper trading system"
   ```
3. Create the repo without pushing yet, so the secrets are in place before the first run:

   ```sh
   gh repo create crypto-algo-trading --public --source .     # or --private
   ```

## 3. Add the Telegram secrets

With both values in `.env` (see the end of this page), `gh secret set -f .env` sets them in one go.
Otherwise each command asks for the value, so it never appears on screen or in your history:

```sh
gh secret set TELEGRAM_BOT_TOKEN
gh secret set TELEGRAM_CHAT_ID
```

Or on the website: **Settings → Secrets and variables → Actions → New repository secret**.

## 4. Push and start

```sh
git push -u origin main
gh workflow run paper.yml
gh run watch
```

After two or three minutes you should get "👋 Paper trading has started" on Telegram. If you don't,
open the run under the repo's **Actions** tab. From here it runs every hour.

If the last step of the run fails with a permission error, set **Settings → Actions → General →
Workflow permissions** to **Read and write permissions**.

## 5. Turn on the website

**Settings → Pages → Build and deployment → Source: GitHub Actions.** Every run then publishes the
dashboard at `https://<your-username>.github.io/crypto-algo-trading/`. Put that address in
`dashboard_url` in `config/paper.yaml`; the morning message links to it.

## 6. Make the hourly start reliable

GitHub's own timer is free but unreliable: it often starts the bot only every 4 to 12 hours.
Nothing is lost when that happens (missed candles are caught up), but the morning message comes
late and the fill prices are measured late. A free outside timer fixes it by asking GitHub to
start the bot every hour. GitHub's timer stays on as a backup.

1. **Create a key that can only start this workflow.** On GitHub: profile picture → **Settings →
   Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
   - Name: `hourly trigger`. Expiration: 1 year (put a reminder in your calendar to renew it).
   - Repository access: **Only select repositories** → `crypto-algo-trading`.
   - Permissions → Repository permissions → **Actions: Read and write**. Nothing else.
   - Generate, and copy the token (starts with `github_pat_`). It can start or cancel runs of
     this repo's workflows and read their logs, but it can't change code, secrets or settings.
2. **Create a free account at [cron-job.org](https://cron-job.org)** and add a cronjob:
   - URL: `https://api.github.com/repos/<your-username>/crypto-algo-trading/actions/workflows/paper.yml/dispatches`
   - Schedule: every hour, at minute 5.
   - Under **Advanced**: request method **POST**; request body `{"ref":"main"}`; headers:
     - `Authorization`: `Bearer github_pat_…` (your token)
     - `Accept`: `application/vnd.github+json`
     - `X-GitHub-Api-Version`: `2022-11-28`
   - Save, then press **Test run**. GitHub answers `204` when it worked, and a new run appears
     under the repo's **Actions** tab.
3. If the token expires or is revoked, the bot falls back to GitHub's slow timer and tells you
   on Telegram when it starts more than 12 hours late.

## What to expect

- **Days or weeks with few trades.** Most strategies decide once a day and stay in cash when the
  market is falling.
- **Messages:** every trade, any problem, any tripped safety limit, any change in a strategy's
  go-live status, a short summary every morning shortly after 08:00 (Madrid), and a longer one on
  Mondays.
- **Late runs.** Without step 6, GitHub can start the bot hours late. The next run catches up;
  no candle is lost or counted twice. After a gap of more than 12 hours, Telegram says so.
- **A failed run** also triggers an email from GitHub. A repeating problem is reported on Telegram
  at most every six hours.
- **Silence.** The bot can't tell you that GitHub has stopped starting it. If no morning
  message arrives, look at the Actions tab. GitHub also switches off schedules in public repos after 60 days
  without activity; the hourly saved state should count as activity, but GitHub doesn't define it.

## Controls

| To do this | Do this |
|------------|---------|
| Stop all buying (selling still works) | Set `trading_enabled: false` in `config/risk.yaml` and push |
| Stop everything | **Actions → paper → ⋯ → Disable workflow**. After more than 4 months off, prices can't be caught up and the 4h strategy needs a new version |
| Let a strategy buy again after its 30% drawdown stop | **Actions → paper → Run workflow**, and enter its name, e.g. `rotation_1d` |
| Change a strategy's settings | Raise its `version` and validate it again. It then starts a new paper account; the old one is kept in `archive/` on the `state` branch |
| Look at the record | The `state` branch: one file per strategy, one commit per run |

## Running it on your own computer

Optional, and separate from the GitHub record. Copy `.env.example` to `.env`, fill it in, then:

```sh
set -a; source .env; set +a
python -m bot paper-run
```
