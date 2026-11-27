//! The paths of langchain-rust 8 alone, which the CI runs on 8 alone: its own Ollama LLM
//! (the `ollama` feature) with the tools agent on a scripted Ollama, AgentExecutor's `stream_events` with each tool's
//! start and end, and the ReAct agent, whose model writes `Action Input:` as text. The tools call a stub of the API.

mod common;

use std::sync::{Arc, Mutex};

use common::{Answer, Request, serve};
use futures::StreamExt;
use langchain_rust::{
    agent::{AgentExecutor, AgentStreamEvent, OpenAiToolAgentBuilder, ReActAgentBuilder},
    chain::Chain,
    llm::{
        ollama::client::{Ollama, OllamaClient},
        openai::{OpenAI, OpenAIConfig},
    },
    prompt_args,
};
use langchain_rust_datacircle::Datacircle;
use serde_json::{Value, json};

/// The calls the scripted model makes in its first turn: a tool and its arguments.
const SCRIPT: [(&str, &str); 4] = [
    ("datacircle_list_apis", r#"{"query":"email finder"}"#),
    ("datacircle_best_plans", r#"{"slug":"email-finder","limit":2}"#),
    ("datacircle_search_plans", r#"{"query":"bright data","sort":"price"}"#),
    ("datacircle_provider", r#"{"slug":"Bright Data"}"#),
];

const WANT: [&str; 4] = [
    r#""slug":"email-finder""#,
    r#""rank":1"#,
    r#""provider":"Bright Data""#,
    r#""about":"Bright Data has plans on"#,
];

async fn stub_api() -> String {
    serve(|request: Request| async move {
        match request.path() {
            "/apis" => Answer::json(200, r#"[{"api":"Employee email","slug":"email-finder","plans":3}]"#),
            "/apis/email-finder/best" => Answer::json(
                200,
                r#"{"api":"Employee email","slug":"email-finder","plans":[{"provider":"A","rank":1}]}"#,
            ),
            "/plans" => Answer::json(200, r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2}]}"#),
            "/providers/bright-data" => Answer::json(
                200,
                r#"{"provider":"Bright Data","apis":[{"api":"Employee email","slug":"email-finder","rank":4,"plans":[]}]}"#,
            ),
            _ => Answer::json(404, r#"{"error":"no such slug"}"#),
        }
    })
    .await
}

fn datacircle(api: &str) -> Datacircle {
    Datacircle::builder().base_url(api).build()
}

/// A scripted Ollama: /api/chat answers the four calls first, then DONE once tool messages come back; the tool
/// messages it got are kept.
async fn scripted_ollama(results: Arc<Mutex<Vec<String>>>) -> String {
    serve(move |request: Request| {
        let results = Arc::clone(&results);
        async move {
            if request.path() != "/api/chat" {
                return Answer::json(404, r#"{"error":"not scripted"}"#);
            }
            let body = request.json();
            let tools: Vec<&str> = body["tools"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|tool| tool["function"]["name"].as_str())
                .collect();
            assert_eq!(tools.len(), 4, "the four tools, sent to Ollama: {body}");
            let got: Vec<String> = body["messages"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|message| message["role"] == "tool")
                .map(|message| message["content"].as_str().unwrap_or_default().to_owned())
                .collect();
            let message = if got.is_empty() {
                let calls: Vec<Value> = SCRIPT
                    .iter()
                    .map(|(name, args)| {
                        json!({"function": {"name": name, "arguments": serde_json::from_str::<Value>(args).unwrap()}})
                    })
                    .collect();
                json!({"role": "assistant", "content": "", "tool_calls": calls})
            } else {
                *results.lock().unwrap() = got;
                json!({"role": "assistant", "content": "DONE"})
            };
            let done = json!({"model": "scripted", "created_at": "2026-11-28T00:00:00Z", "message": message, "done": true, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5});
            if body["stream"] == true {
                let last = json!({"model": "scripted", "created_at": "2026-11-28T00:00:00Z", "message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5});
                let mut first = done.clone();
                first["done"] = json!(false);
                return Answer {
                    status: 200,
                    headers: vec![("Content-Type".into(), "application/x-ndjson".into())],
                    body: format!("{first}\n{last}\n").into_bytes(),
                    delay: None,
                };
            }
            Answer::json(200, done.to_string())
        }
    })
    .await
}

fn ollama(base: &str) -> Ollama {
    let client = OllamaClient::try_new(base).expect("an Ollama address");
    Ollama::new(Arc::new(client), "qwen2.5:3b", None)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tools_agent_on_ollama() {
    let api = stub_api().await;
    let results = Arc::new(Mutex::new(Vec::new()));
    let base = scripted_ollama(Arc::clone(&results)).await;
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&datacircle(&api).tools())
        .build(ollama(&base))
        .expect("an agent");
    let answer = AgentExecutor::from_agent(agent)
        .invoke(prompt_args! { "input" => "Which email finder API is the best?" })
        .await
        .expect("the run's answer");
    assert_eq!(answer, "DONE");
    let results = results.lock().unwrap();
    assert_eq!(results.len(), 4, "{results:?}");
    for (result, want) in results.iter().zip(WANT) {
        assert!(result.contains(want), "{result}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn streamed_events() {
    let api = stub_api().await;
    let results = Arc::new(Mutex::new(Vec::new()));
    let base = scripted_ollama(Arc::clone(&results)).await;
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&datacircle(&api).tools())
        .build(ollama(&base))
        .expect("an agent");
    let executor = AgentExecutor::from_agent(agent);
    let mut events = executor.stream_events(prompt_args! { "input" => "Which email finder API is the best?" });
    let (mut started, mut ended, mut finish) = (Vec::new(), Vec::new(), None);
    while let Some(event) = events.next().await {
        match event.expect("an event") {
            AgentStreamEvent::ToolStart { tool, .. } => started.push(tool),
            AgentStreamEvent::ToolEnd { tool, output } => ended.push((tool, output)),
            AgentStreamEvent::Finish { output } => finish = Some(output),
            _ => {}
        }
    }
    assert_eq!(started, SCRIPT.map(|(name, _)| name.to_owned()));
    for ((tool, output), want) in ended.iter().zip(WANT) {
        assert!(output.contains(want), "{tool}: {output}");
    }
    assert_eq!(finish.as_deref(), Some("DONE"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn react_agent() {
    let api = stub_api().await;
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&prompts);
    let model = serve(move |request: Request| {
        let kept = Arc::clone(&kept);
        async move {
            let body = request.json();
            let text: String = body["messages"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|message| message["content"].as_str().unwrap_or_default().to_owned())
                .collect::<Vec<_>>()
                .join("\n");
            // The tools' answers, JSON objects, never the prompt's own "Observation: the result of the action".
            let observations = text.matches("\nObservation: {").count();
            kept.lock().unwrap().push(text);
            let content = match observations {
                0 => "Thought: I need the best plans.\nAction: datacircle_best_plans\nAction Input: \"email-finder\"",
                1 => "Thought: Now the provider.\nAction: datacircle_provider\nAction Input: Bright Data",
                _ => "Thought: I know it.\nFinal Answer: DONE",
            };
            Answer::json(
                200,
                json!({
                    "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "scripted",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop", "logprobs": null}],
                })
                .to_string(),
            )
        }
    })
    .await;
    let llm = OpenAI::new(
        OpenAIConfig::default()
            .with_api_base(format!("{model}/v1"))
            .with_api_key("scripted"),
    )
    .with_model("scripted");
    let agent = ReActAgentBuilder::new()
        .tools(&datacircle(&api).tools())
        .build(llm)
        .expect("an agent");
    let answer = AgentExecutor::from_agent(agent)
        .with_break_if_error(true)
        .invoke(prompt_args! { "input" => "Which email finder API is the best?" })
        .await
        .expect("the run's answer");
    assert_eq!(answer, "DONE");
    let prompts = prompts.lock().unwrap();
    assert_eq!(prompts.len(), 3);
    assert!(
        prompts[0].contains("datacircle_best_plans: Gives an API's plans"),
        "its descriptions in the prompt"
    );
    assert!(prompts[0].contains("Its input: the API's slug"), "the input it takes");
    assert!(
        prompts[1].contains(r#""rank":1"#),
        "the quoted slug read as the slug: {}",
        prompts[1]
    );
    assert!(
        prompts[2].contains("Bright Data has plans on 1 APIs"),
        "a name as text: {}",
        prompts[2]
    );
}
