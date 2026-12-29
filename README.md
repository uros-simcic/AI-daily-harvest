# AI Daily Harvest

[![Daily News Harvest](https://github.com/uros-simcic/AI-daily-harvest/actions/workflows/daily-news-harvest.yml/badge.svg)](https://github.com/uros-simcic/AI-daily-harvest/actions/workflows/daily-news-harvest.yml)

AI news from TechCrunch, VentureBeat and The Rundown, delivered as short,
practical lessons in one daily email.

The app rotates between publishers in batches of up to six stories. It skips
VentureBeat author profiles and advertising pages. VentureBeat business stories
need an explicit AI topic in the feed title or description.

The app chooses one publisher passage per story, favoring concrete events
over commentary. When a price follows a sentence giving a free allowance,
the app can keep both sentences together as evidence. Groq writes lessons and
reviews the locally checked drafts using `openai/gpt-oss-120b`. Up to three
batches cover 18 candidates within six requests. A provider error stops further
batches. Deferred stories remain eligible on a later run while still in the feeds.
The reviewer selects a draft and cites the supporting publisher text. It can also
select a complete standalone publisher sentence within the word limit. The log
records the candidates and decision for each reviewed story.
When the reviewer declines the drafts, a directly quoted measurement can pass
a separate local check of the named subject, metric, value, units and surrounding
qualifiers. Logs identify this path.

The leading publisher label links to the article. Each lesson is at most 16 words.
Both editing passes ask for a sentence that makes sense without the headline.
Local checks reject common unresolved references in drafts and quoted replacements.
Confirmed editorial stories can use a labeled original title of up to 16 words.
The log counts lessons and headline fallbacks. Selection logs distinguish
excluded and deferred stories.

Runs for free on GitHub Actions.

## Setup

```bash
git clone git@github.com:uros-simcic/AI-daily-harvest.git
cd AI-daily-harvest
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your values
```

| Variable             | Value                                                              |
| -------------------- | ------------------------------------------------------------------ |
| `GROQ_API_KEY`    | from [Groq API Keys](https://console.groq.com/keys)              |
| `GMAIL_USER`         | Gmail address that sends the email                                 |
| `GMAIL_APP_PASSWORD` | app password from [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) — requires 2-step verification, never your real password |
| `GMAIL_TO`           | recipient address(es), comma-separated                             |

Test it:

```bash
python fetch_and_summarize.py
```

Running it again right away should print `nothing new today` — already
sent articles are remembered in `seen_titles.txt`.

## Daily schedule

The workflow is scheduled for 06:00 UTC, with a backup at 09:00 UTC.
GitHub can delay or drop either trigger. Both use the Ljubljana calendar day and
only one can run at a time for the production branch. Before contacting Gmail,
the workflow records a delivery attempt. A later run for the same day skips
before calling Groq. An interrupted or uncertain attempt requires checking
delivery before any manual recovery.

Merge workflow changes using a merge commit from the repository owner's GitHub
session. Add the four variables above as repository secrets under
**Settings → Secrets and variables → Actions**.

For an independent missed-delivery alert, create a daily cron check on
[Healthchecks.io](https://healthchecks.io/docs/cron/) for `0 6 * * *` UTC with a
3-hour, 30-minute grace period and an email notification. Save its ping URL as the
`HARVEST_HEALTHCHECK_URL` Actions secret. The workflow pings only after Gmail
accepts the digest. A day without eligible stories also produces no ping.

The sent-articles list is carried between runs by the Actions cache.

## Adding a subscriber

Append the address to `GMAIL_TO` (comma-separated) in your `.env` and in
the repository secret. Recipients are BCC'd and never see each other.

## See also

[yt-weekly-review](https://github.com/uros-simcic/yt-weekly-review) —
YouTube channels, reviewed weekly: three timestamped key takes per new
video, one email every Sunday.

## License

[MIT](LICENSE)

## Preview without sending

Select the manual workflow preview input to generate takeaways for review.
Locally, set `HARVEST_PREVIEW=1`; only `GROQ_API_KEY` is required.
Preview HTML appears in workflow output.

### SMTP outcomes

Logs report SMTP acceptance counts and distinguish partial refusal, rejection
and uncertain delivery. Article history is updated after SMTP accepts at least
one recipient. Exclusion logs identify why individual articles were omitted.
