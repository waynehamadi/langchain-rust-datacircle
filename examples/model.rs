//! A model answers a question with the four tools, through langchain-rust's tools agent: each tool it runs, what the
//! tool gave back and the run's answer. langchain-rust 8, with its `ollama` feature.
//!
//! `cargo run --example model -- <ollama|openai> <model> "<question>"`, like
//! `ollama qwen2.5:3b "Which email finder API is the best?"`: `ollama` is langchain-rust's own Ollama LLM, `openai` its
//! OpenAI LLM on Ollama's OpenAI API (`OllamaConfig`). `OLLAMA_ENDPOINT=http://127.0.0.1:11434` points both at
//! another Ollama.

use std::sync::Arc;

use futures::StreamExt;
use langchain_rust::{
    agent::{AgentExecutor, AgentStreamEvent, OpenAiToolAgentBuilder},
    llm::{
        ollama::{
            client::{Ollama, OllamaClient},
            openai::OllamaConfig,
        },
        openai::OpenAI,
    },
    prompt_args,
};
use langchain_rust_datacircle::Datacircle;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let llm = args.next().ok_or("ollama or openai")?;
    let model = args.next().ok_or("a model")?;
    let question = args.next().ok_or("a question")?;
    let endpoint = std::env::var("OLLAMA_ENDPOINT").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
    let tools = Datacircle::new().tools();
    let builder = OpenAiToolAgentBuilder::new().tools(&tools);
    let executor = match llm.as_str() {
        "ollama" => {
            let client = OllamaClient::try_new(endpoint.as_str())?;
            AgentExecutor::from_agent(builder.build(Ollama::new(Arc::new(client), model, None))?)
        }
        "openai" => {
            let config = OllamaConfig::default().with_api_base(format!("{}/v1", endpoint.trim_end_matches('/')));
            AgentExecutor::from_agent(builder.build(OpenAI::new(config).with_model(model))?)
        }
        _ => return Err("ollama or openai".into()),
    }
    .with_max_iterations(6)
    .with_break_if_error(true);
    let mut events = executor.stream_events(prompt_args! { "input" => question });
    while let Some(event) = events.next().await {
        match event? {
            AgentStreamEvent::ToolStart { tool, input } => println!("call: {tool} {input}"),
            AgentStreamEvent::ToolEnd { tool, output } => {
                println!("answer: {tool} {}", output.chars().take(300).collect::<String>())
            }
            AgentStreamEvent::Finish { output } => println!("text: {output}"),
            _ => {}
        }
    }
    Ok(())
}
