//! Four [langchain-rust](https://github.com/Abraxas-365/langchain-rust) tools on Datacircle's open API: find the best
//! GTM APIs.
//!
//! We benchmark all the GTM APIs and we put the results on our website, <https://datacircle.dev>. The API needs no key
//! and no account: <https://api.datacircle.dev/v1> (its spec: <https://api.datacircle.dev/v1/openapi.json>).
//!
//! | Tool | Call | What it gives |
//! |---|---|---|
//! | `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
//! | `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
//! | `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
//! | `datacircle_provider` | `GET /providers/{slug}?plans=best` | the APIs one provider sells, its rank and best plan on each |
//!
//! [`Datacircle::tools`] gives them as langchain-rust [`Tool`]s for an agent's `tools`, beside an app's own, on any of
//! its LLMs. Each answers with the API's JSON, or `{"error": ...}` saying what to send instead, which the model reads
//! and acts on: a tool never fails the agent's run, `with_break_if_error(true)` or not.
//!
//! ```no_run
//! use langchain_rust::{
//!     agent::{AgentExecutor, OpenAiToolAgentBuilder},
//!     chain::Chain,
//!     llm::openai::OpenAI,
//!     prompt_args,
//! };
//! use langchain_rust_datacircle::Datacircle;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let agent = OpenAiToolAgentBuilder::new()
//!     .tools(&Datacircle::new().tools())
//!     .build(OpenAI::default().with_model("gpt-5-mini"))?;
//! let executor = AgentExecutor::from_agent(agent);
//! let answer = executor
//!     .invoke(prompt_args! { "input" => "Which email finder API is the best?" })
//!     .await?;
//! println!("{answer}");
//! # Ok(())
//! # }
//! ```

// The README's examples, compiled as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod client;
mod error;
mod logic;
mod tools;

pub use client::BASE_URL;
pub use error::Error;
pub use logic::{BestPlansArgs, ListApisArgs, ProviderArgs, SearchPlansArgs};

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use langchain_rust::tools::Tool;
use serde_json::Value;

/// The four tools' names, in the order the crate gives them.
pub const NAMES: [&str; 4] = [
    tools::LIST_APIS,
    tools::BEST_PLANS,
    tools::SEARCH_PLANS,
    tools::PROVIDER,
];

/// Datacircle's open API: its tools as langchain-rust takes them, and its calls. Cheap to clone: its clones, and the
/// tools it gives, share one HTTP client.
#[derive(Clone, Debug)]
pub struct Datacircle {
    client: Arc<client::Client>,
}

impl Default for Datacircle {
    fn default() -> Self {
        Self::new()
    }
}

impl Datacircle {
    /// Calls [`BASE_URL`], each call waiting 30 s at most.
    pub fn new() -> Self {
        Self::builder().build()
    }

    /// Sets where the tools call, and how long a call may take.
    pub fn builder() -> DatacircleBuilder {
        DatacircleBuilder::default()
    }

    /// The four tools, for an agent builder's `tools` beside an app's own.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        NAMES
            .iter()
            .filter_map(|name| self.tool(name))
            .map(|tool| Arc::new(tool) as Arc<dyn Tool>)
            .collect()
    }

    /// One of the four by its name, like `datacircle_best_plans`; `None` for another name.
    pub fn tool(&self, name: &str) -> Option<DatacircleTool> {
        let (name, about) = tools::ABOUT.iter().find(|(known, _)| *known == name)?;
        Some(DatacircleTool {
            name,
            about,
            client: Arc::clone(&self.client),
        })
    }

    /// Runs one tool by its name with its input as a model wrote it (a JSON object of its arguments, or its main
    /// argument as text): the text the model reads back, the answer's JSON or `{"error": ...}`.
    pub async fn call(&self, name: &str, input: &str) -> String {
        tools::output(tools::call(&self.client, name, &tools::input(name, input)).await)
    }

    /// `datacircle_list_apis`: the APIs on the sheet, those whose name holds the most of `query`'s words first.
    pub async fn list_apis(&self, args: ListApisArgs) -> Result<Value, Error> {
        logic::list_apis(&self.client, args).await
    }

    /// `datacircle_best_plans`: an API's plans, best first.
    pub async fn best_plans(&self, args: BestPlansArgs) -> Result<Value, Error> {
        logic::best_plans(&self.client, args).await
    }

    /// `datacircle_search_plans`: the plans of every API or one, by provider or plan name.
    pub async fn search_plans(&self, args: SearchPlansArgs) -> Result<Value, Error> {
        logic::search_plans(&self.client, args).await
    }

    /// `datacircle_provider`: the APIs one provider sells and its rank on each, its best rank first.
    pub async fn provider(&self, args: ProviderArgs) -> Result<Value, Error> {
        logic::provider(&self.client, args).await
    }
}

/// One of the four tools, a langchain-rust [`Tool`]: its name, its description, its arguments' JSON schema, and its
/// call, which answers the API's JSON or `{"error": ...}` with what to send instead.
#[derive(Clone, Debug)]
pub struct DatacircleTool {
    name: &'static str,
    about: &'static str,
    client: Arc<client::Client>,
}

#[async_trait]
impl Tool for DatacircleTool {
    fn name(&self) -> String {
        self.name.to_owned()
    }

    fn description(&self) -> String {
        self.about.to_owned()
    }

    fn parameters(&self) -> Value {
        tools::parameters(self.name)
    }

    /// The model's input: a JSON object of the tool's arguments, or text, its main argument.
    async fn parse_input(&self, input: &str) -> Value {
        tools::input(self.name, input)
    }

    /// Never an `Err`: what went wrong is the model's to read, as `{"error": ...}`, so that it can call again.
    async fn run(&self, input: Value) -> Result<String, Box<dyn std::error::Error>> {
        Ok(tools::output(tools::call(&self.client, self.name, &input).await))
    }
}

/// Builds a [`Datacircle`]: where it calls and how long a call may take.
#[derive(Debug, Default)]
pub struct DatacircleBuilder {
    base_url: Option<String>,
    timeout: Option<Duration>,
    http: Option<reqwest::Client>,
}

impl DatacircleBuilder {
    /// The API's address, [`BASE_URL`] when left out.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// How long one call may take, 30 s when left out. A 429 is waited for once on top of it, as its Retry-After
    /// says, a minute at most.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// An HTTP client of the app's own (its proxy, its TLS): its own timeout then holds, [`Self::timeout`] none.
    pub fn http_client(mut self, http: reqwest::Client) -> Self {
        self.http = Some(http);
        self
    }

    /// The [`Datacircle`] these settings make.
    pub fn build(self) -> Datacircle {
        let base = self
            .base_url
            .unwrap_or_else(|| BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = self.http.unwrap_or_else(|| {
            reqwest::Client::builder()
                .timeout(self.timeout.unwrap_or(Duration::from_secs(30)))
                .build()
                .unwrap_or_default()
        });
        Datacircle {
            client: Arc::new(client::Client::new(base, http)),
        }
    }
}
