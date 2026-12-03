# Menu bar app

## Memory

| State | RAM |
| --- | ---: |
| Waiting for the first request | About 32 MB |
| Idle after an answer | About 51–57 MB |
| Reading a prompt or generating | Budget about 18 GB |

Measured on the M2 Air with an 805-token prompt, a 100k context limit and
the drafter enabled. The active budget combines a measured 5.3 GB server
footprint with up to 12.7 GB of file-backed model weights; it is not a
measurement of resident RAM. The menu bar app adds about 25 MB. Longer
prompts and images change memory use.

**Instant** unload is the app’s default: after one idle second it saves
conversation state and releases the model’s working memory. The leaf
becomes an outline; the next message loads the model automatically.
After a tool call, the model stays loaded for 4 times the usual wait for
a tool result (at most 30 seconds), so that the client can send the
result without a reload.

Conversations of at least 512 tokens can reuse saved state. Shorter ones
are processed again, and your client still sends the history as usual.
Warm reloads took about 0.1 seconds; the first token with a saved prefix
took 0.5–1.2 seconds. Cold starts take longer.

## Menu

The leaf is filled while the model is loaded or answering, and an outline
when unloaded. The menu shows the server’s memory use, how much of the
last prompt was cached, and its generation speed.

- **Unload now** releases memory after the current answer.
- **Unload after** selects Instant, 1, 5, 15 or 60 minutes, or Never.
  Existing saved preferences are kept when you update the app.
- **Context** selects 32k or 100k tokens; the default is 100k.
- **Start at login** opens Gall when you sign in.
- **Allow other devices on the network** enables network access with an
  API key. Use **Copy key** to configure the other device’s client, with
  your Mac’s network address in place of `127.0.0.1`.
- **Telegram bridge** passes your Telegram messages to the model while
  Gall runs. See [Telegram bridge](#telegram-bridge).
- **Open log** opens the server log in Console.

Changing the unload, context or network setting restarts the server.
**Quit Gall** saves eligible conversation state and stops it. Gall runs as
your user and does not prevent your Mac from sleeping, except while the
Telegram bridge is on.

## Telegram bridge

The bridge lets you message the model from your phone while Gall runs on
your Mac. Each message goes to [hax](https://github.com/OleksandrChekhovskyi/hax),
a small coding agent that runs as you and uses Gall's model. The bridge
sends hax's answer back.

1. Install hax: `brew install oleksandrchekhovskyi/hax/hax`, or see
   below for another agent.
2. Message @BotFather in Telegram, send `/newbot`, and keep the token.
   Find your own numeric ID with @userinfobot.
3. Put both in `~/.config/gall/bridge`, and run
   `chmod 600 ~/.config/gall/bridge`:

   ```sh
   TELEGRAM_BOT_TOKEN=123456:ABC...
   TELEGRAM_ALLOWED_USERS=12345678   # comma separated
   ```

4. Turn on **Settings** > **Telegram bridge**.

While the bridge is on, the Mac does not go to sleep when it is idle or
when you close the lid. It can get warm in a closed bag.

To save power, turn on **Settings** > **Wake every 5 minutes**. With the
lid closed, the Mac then sleeps and wakes every 5 minutes to look for
messages. A reply can take up to 5 minutes. The Mac goes back to sleep
30 seconds after a wake, or 2 minutes after the last message. To
schedule a wake, macOS needs administrator rights: the first time, Gall
asks for your password and installs `/etc/sudoers.d/gall`, which lets it
run only `pmset schedule wake`. To remove it, run
`sudo rm /etc/sudoers.d/gall`.

The agent works in `~/Gall`; set `BOT_DIR` in the file to change this.
A run stops after `TIMEOUT` seconds
(default 1800). The log is `~/.cache/gall/bridge.log`.

- Any message continues the same conversation. `/new` starts a new one.
- A message that you send during a run waits for it. `/stop` stops the
  run; the conversation keeps the completed work.
- The model can send you a file: it runs `send FILE [caption]`. An image
  of less than 10 MB arrives as a photo, any other file as a document.
- Messages and answers are kept on disk until they are done, so a quit
  or a lost network loses none. An answer that Telegram does not take
  is sent again.
- A draft at the foot of the chat shows the tool that hax ran last, or
  "working" for another agent.
- A photo is saved in `img/`, and the model looks at it.
- `AGENTS.md` in the folder tells the model to reply without markdown
  and how to send a file. Edit it to give the model other rules.

To use another coding agent, set `AGENT` in the file to a command. The
command reads the message on standard input and writes the answer on
standard output. It gets these variables:

- `GALL_URL`, `GALL_KEY` and `GALL_MODEL`: the endpoint, its key and the
  model name. Set up your agent to use them, or another model.
- `CONTINUE`: empty for the first message of a conversation, `1` after.

For example, hax without the tool drafts:

```sh
AGENT='hax -p ${CONTINUE:+--continue} --provider=llamacpp --model=$GALL_MODEL'
```

hax has no approval prompts. It runs whatever the model decides to run,
as your user. Keep `TELEGRAM_ALLOWED_USERS` to yourself, and keep the
token secret.
