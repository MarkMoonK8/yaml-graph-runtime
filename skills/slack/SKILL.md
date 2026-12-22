---
name: slack
description: Sends a message to a Slack channel. The bot must be a member of the channel.
run: send.py:send
config:
  token: ${env.SLACK_BOT_TOKEN}
  channel: ${env.SLACK_CHANNEL}
  dry_run: ${dry_run}               # true: nothing is posted
---
The text is posted to Slack as it is. Use Slack formatting only: `*bold*`, `code`, `-` for lists.
No Markdown headings (`#`), tables or `**bold**`.
