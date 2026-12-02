# Datacircle tools for langchain-rust

Find the best GTM APIs. We benchmark all the GTM APIs and we put the results on our website: https://datacircle.dev

This Rust crate gives [langchain-rust](https://github.com/Abraxas-365/langchain-rust) four tools on Datacircle's open API, https://api.datacircle.dev/v1. They work with every agent and LLM of langchain-rust. You need no key and no account.

| Tool | What the tool gives | Call |
| --- | --- | --- |
| `datacircle_list_apis` | Every GTM API on Datacircle, with the API's slug, number of plans, number of providers and best plan | `GET /apis` |
| `datacircle_best_plans` | One API's plans, sorted by score out of 100, best first. Each plan comes with a rank and a price per 1,000 calls | `GET /apis/{slug}/best` |
| `datacircle_search_plans` | Plans that match a provider or plan name, on all APIs or on one API. Sort by score, provider or price | `GET /plans` |
| `datacircle_provider` | The APIs a provider sells, the provider's rank on each API and its best plan there | `GET /providers/{slug}?plans=best` |

## Install

```sh
cargo add langchain-rust-datacircle --git https://github.com/waynehamadi/langchain-rust-datacircle --tag v0.1.1
```

It works with langchain-rust 4.6 to 8. It needs Rust 1.88 or later, and langchain-rust 7 and 8 need Rust 1.90 or later. The tools use your app's own langchain-rust, with the features you chose.

On a langchain-rust older than 8, your app and the tools need the same langchain-rust. If `cargo tree -i langchain-rust@8.0.0` shows the tools on langchain-rust 8, run this once (put your own version in place of 4.6.0):

```sh
cargo update -p langchain-rust@8.0.0 --precise 4.6.0
```

## Use

`tools()` gives the four tools as a `Vec<Arc<dyn Tool>>` for an agent's `tools`:

```rust,no_run
use langchain_rust::{
    agent::{AgentExecutor, OpenAiToolAgentBuilder},
    chain::Chain,
    llm::openai::OpenAI,
    prompt_args,
};
use langchain_rust_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&Datacircle::new().tools())
        .build(OpenAI::default().with_model("gpt-5-mini"))?; // OPENAI_API_KEY
    let executor = AgentExecutor::from_agent(agent);
    let answer = executor
        .invoke(prompt_args! { "input" => "Which 3 providers are best for an email finder API?" })
        .await?;
    println!("{answer}");
    Ok(())
}
```

Your own tools go beside the four: push them onto the same `Vec`, or give `Datacircle::new().tool("datacircle_best_plans")` alone.

Any LLM of langchain-rust works the same way, like a local one on Ollama with its `ollama` feature: `.build(Ollama::default().with_model("qwen2.5:3b"))`. So do `ConversationalAgentBuilder` and, from langchain-rust 7, `ReActAgentBuilder`, whose models see only the tools' descriptions: each description says what input to write, and a tool takes either a JSON object of its arguments or its main argument as text, like `email-finder` or `Bright Data`.

## Call a tool yourself

`call` runs one tool by its name and its input, and gives the text the model would read. The typed calls give the JSON:

```rust,no_run
use langchain_rust_datacircle::{BestPlansArgs, Datacircle};

#[tokio::main]
async fn main() -> Result<(), langchain_rust_datacircle::Error> {
    let datacircle = Datacircle::new();
    println!("{}", datacircle.call("datacircle_best_plans", r#"{"slug": "email-finder", "limit": 3}"#).await);
    let plans = datacircle
        .best_plans(BestPlansArgs { slug: Some("email-finder".into()), limit: Some(3) })
        .await?;
    println!("{plans}");
    Ok(())
}
```

## What a tool gives

Each tool gives back a JSON object. Each plan comes with its rank, provider, plan, score, price per 1,000 (`perThousand`, in dollars) and its page on datacircle.dev. That page lists every field. A tool also takes an API's or a provider's name where it asks for a slug.

When the API gives no data, like for a slug it doesn't know, the model gets `{"error": "..."}` with the API's own words and what to send instead, so the model can call again. A network failure is given the same way. A tool never returns an `Err`, so it never stops the agent's run, even with `with_break_if_error(true)`. The typed calls give it as an `Error`, with `status()` and `is_retryable()`.

## Settings

```rust,no_run
use std::time::Duration;
use langchain_rust_datacircle::Datacircle;

let datacircle = Datacircle::builder()
    .timeout(Duration::from_secs(10)) // 30 s when left out
    .build();
```

`.http_client(...)` takes a `reqwest::Client` of your own (a proxy, your TLS). The crate's calls use rustls. The `native-tls` feature uses your system's TLS instead: `default-features = false, features = ["native-tls"]`.

## Network

Each tool call makes one HTTPS GET request to https://api.datacircle.dev/v1, or a few when a tool tries a name again another way, and nothing else. The request holds only the tool's own arguments: no key, no config, nothing from your chats. The API takes up to 60 calls a minute from one IP address. The tool waits once, for a minute at most, when the API asks the tool to wait. The crate stores nothing.

## Links

- Datacircle: https://datacircle.dev
- The API: https://datacircle.dev/api
- The API's spec: https://api.datacircle.dev/v1/openapi.json
- What each key means: https://datacircle.dev/fields

MIT license.
