# Gall

> **gall** /ɡɔːl/ *noun*
> 1. A growth that forms on a plant where an insect lays its eggs; the oak
>    gall, or oak apple, is the source of the tannin in iron gall ink.
> 2. Bold and impudent behaviour.

Gall runs Thinking Machines' Inkling-2-Mini on an Apple silicon Mac with
24 GB of memory. It serves the model on your Mac as an API for OpenAI and
Anthropic clients. Gall supports text, images, tool calls and structured
JSON output.

The app is in the menu bar. After each answer, it unloads the model and
saves the conversation state to disk. The next message continues from
that state.

On an M2 MacBook Air, Gall generates about 25 tokens per second. An idle
server uses about 50 MB of memory. Allow about 18 GB while it answers.

## Get started

You need:

- An Apple silicon Mac with at least 24 GB of memory
- macOS 15 or later
- 14 GB of free disk space

Tests used only an M2 MacBook Air with macOS 27.2.

1. Download `Gall.dmg` from the
   [releases page](https://github.com/ltrgoddard/gall/releases).
2. Move `Gall.app` to Applications. Then, open the app.
3. The release is not notarized, so macOS blocks the first launch.
   Select **Done**. Then, in **System Settings** > **Privacy & Security**,
   select **Open Anyway**.
4. Wait for the model download (12.8 GB). The menu bar shows the progress.
5. Select **Copy endpoint**. Then, paste the endpoint into your client.
6. Use `inkling-2-mini` as the model name.

| API | Endpoint |
| --- | --- |
| OpenAI | `http://127.0.0.1:9940/v1` |
| Anthropic | `http://127.0.0.1:9940/v1/messages` |

For an Anthropic client, first set **Settings** > **API** to
**Anthropic**.

Gall is only the model server. Use your own chat or coding client. Gall
accepts a request when the menu shows **Ready** or **Unloaded**.

## Documentation

- [Menu bar app](docs/APP.md): settings, memory and the Telegram bridge
- [Command line and API](docs/API.md): terminal installation and endpoints
- [Engine](docs/ENGINE.md): design, performance and validation
- [Speculative decoding](docs/DRAFT.md): the drafter
- [Limits](docs/LIMITS.md): performance limits and open work
- [Untried ideas](docs/IDEAS.md): a brainstorm of ways past the byte floor
- [Releasing](docs/RELEASE.md): signed builds
- [Agent notes](AGENTS.md) and [reference tools](tools/README.md): engine
  development

## Build from source

Install Rust and the Apple command-line developer tools. Then run:

```sh
mac/build
open target/Gall.app
```

## License

Gall is MIT licensed. Parts derive from llama.cpp and ggml. See
[NOTICE](NOTICE). The model has a separate license.
