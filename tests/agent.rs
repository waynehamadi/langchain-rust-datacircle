//! langchain-rust's own agents, as an app runs them, with the four tools beside an app's own: AgentExecutor on a
//! scripted model on 127.0.0.1. Its OpenAI tools agent calls all five in one turn through langchain-rust's OpenAI LLM
//! (and its Ollama config of it), and its conversational agent, whose model sees only the tools' descriptions, calls
//! two with text and with a JSON object; the test reads what the model got back. On every langchain-rust the crate
//! takes (4.6 to 8). The tools call a stub of the API, or the API itself with `DATACIRCLE_LIVE=1`.

mod common;

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use common::{Answer, Request, serve};
use langchain_rust::{
    agent::{AgentExecutor, ConversationalAgentBuilder, OpenAiToolAgentBuilder},
    chain::Chain,
    llm::{
        ollama::openai::OllamaConfig,
        openai::{OpenAI, OpenAIConfig},
    },
    prompt_args,
    tools::Tool,
};
use langchain_rust_datacircle::Datacircle;
use serde_json::{Value, json};

/// The calls the scripted model makes in its first turn: an id, a tool, its arguments.
const SCRIPT: [(&str, &str, &str); 6] = [
    ("c1", "datacircle_list_apis", r#"{"query":"email finder","limit":2}"#),
    ("c2", "datacircle_best_plans", r#"{"slug":"email-finder","limit":2}"#),
    (
        "c3",
        "datacircle_search_plans",
        r#"{"query":"bright data","sort":"price","limit":2}"#,
    ),
    ("c4", "datacircle_provider", r#"{"slug":"Bright Data","limit":2}"#),
    ("c5", "datacircle_best_plans", r#"{"slug":"bright-data"}"#),
    ("c6", "get_weather", r#"{"city":"Paris"}"#),
];

/// What each result must hold, in the script's order.
const WANT: [&str; 6] = [
    r#""slug":"email-finder""#,
    r#""rank":1"#,
    r#""provider":"Bright Data""#,
    r#""about":"Bright Data has plans on"#,
    r#"{"error":"Bright Data is a provider, not an API"#,
    "sunny in Paris",
];

/// The conversational agent's model: its actions, one a turn, as markdown JSON, then its answer.
const CONVERSATION: [&str; 3] = [
    "```json\n{\"action\": \"datacircle_best_plans\", \"action_input\": \"email-finder\"}\n```",
    // Its arguments as a JSON object in a string: langchain-rust before 8 takes action_input as a string alone.
    "```json\n{\"action\": \"datacircle_provider\", \"action_input\": \"{\\\"slug\\\": \\\"Bright Data\\\", \\\"limit\\\": 2}\"}\n```",
    "```json\n{\"action\": \"Final Answer\", \"action_input\": \"DONE\"}\n```",
];

/// The app's own tool, beside the four.
struct Weather;

#[async_trait]
impl Tool for Weather {
    fn name(&self) -> String {
        "get_weather".into()
    }

    fn description(&self) -> String {
        "The weather in a city".into()
    }

    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    }

    async fn run(&self, input: Value) -> Result<String, Box<dyn std::error::Error>> {
        let input: Value = match input {
            Value::String(text) => serde_json::from_str(&text)?,
            other => other,
        };
        Ok(format!("sunny in {}", input["city"].as_str().unwrap_or("nowhere")))
    }
}

/// A request the scripted model got: the tools it was given, and the results it carried, in their order.
#[derive(Clone, Debug, Default)]
struct Seen {
    tools: Vec<Value>,
    results: Vec<String>,
    ids: Vec<String>,
    /// Its last user message, where the conversational agent puts a tool's response.
    last_user: String,
}

async fn scripted_model(seen: Arc<Mutex<Vec<Seen>>>) -> String {
    serve(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            if (request.method.as_str(), request.path()) != ("POST", "/v1/chat/completions") {
                return Answer::json(404, r#"{"error":{"message":"not scripted"}}"#);
            }
            let body = request.json();
            let mut got = Seen {
                tools: body["tools"].as_array().cloned().unwrap_or_default(),
                ..Seen::default()
            };
            let mut responses = 0;
            for message in body["messages"].as_array().into_iter().flatten() {
                let content = message["content"].as_str().unwrap_or_default().to_owned();
                match message["role"].as_str() {
                    Some("tool") => {
                        got.results.push(content);
                        got.ids.push(message["tool_call_id"].as_str().unwrap_or_default().to_owned());
                    }
                    Some("user") => {
                        responses += usize::from(content.starts_with("TOOL RESPONSE"));
                        got.last_user = content;
                    }
                    _ => {}
                }
            }
            let tools_agent = !got.tools.is_empty();
            let first = got.results.is_empty();
            seen.lock().unwrap().push(got);
            if !tools_agent {
                let text = CONVERSATION[responses.min(CONVERSATION.len() - 1)];
                return completion(json!({"role": "assistant", "content": text}), "stop");
            }
            if first {
                let calls: Vec<Value> = SCRIPT
                    .iter()
                    .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
                    .collect();
                completion(json!({"role": "assistant", "content": null, "tool_calls": calls}), "tool_calls")
            } else {
                completion(json!({"role": "assistant", "content": "DONE"}), "stop")
            }
        }
    })
    .await
}

fn completion(message: Value, finish: &str) -> Answer {
    Answer::json(
        200,
        json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "scripted",
            "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": null}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })
        .to_string(),
    )
}

/// The tools the agent gets: the four, then the app's own.
fn tools(api: &str) -> Vec<Arc<dyn Tool>> {
    let datacircle = if std::env::var("DATACIRCLE_LIVE").as_deref() == Ok("1") {
        Datacircle::new()
    } else {
        Datacircle::builder().base_url(api).build()
    };
    let mut tools = datacircle.tools();
    tools.push(Arc::new(Weather));
    tools
}

/// A stub of the API on 127.0.0.1: its address.
async fn stub_api() -> String {
    serve(|request: Request| async move {
        match request.path() {
            "/apis" => Answer::json(
                200,
                r#"[{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A"}}]"#,
            ),
            "/apis/email-finder/best" => Answer::json(
                200,
                r#"{"api":"Employee email","slug":"email-finder","total":3,"plans":[{"provider":"A","rank":1,"score":70.5,"perThousand":1.5}]}"#,
            ),
            "/plans" => Answer::json(
                200,
                r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"perThousand":0.75}]}"#,
            ),
            "/providers/bright-data" => Answer::json(
                200,
                r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"A","rank":4}]}]}"#,
            ),
            path if path.starts_with("/apis/") => Answer::json(404, r#"{"error":"no API has the slug bright-data"}"#),
            _ => Answer::json(404, r#"{"error":"no provider has that slug"}"#),
        }
    })
    .await
}

/// The tools agent's run, its model's requests: the tools it got, then the results of its six calls.
fn check_tools_run(answer: &str, seen: &[Seen]) {
    assert_eq!(answer, "DONE");
    assert_eq!(seen.len(), 2, "one turn of tool calls, then the answer: {seen:?}");
    let names: Vec<&str> = seen[0]
        .tools
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "datacircle_list_apis",
            "datacircle_best_plans",
            "datacircle_search_plans",
            "datacircle_provider",
            "get_weather"
        ]
    );
    let best = &seen[0].tools[1]["function"];
    assert_eq!(best["parameters"]["required"], json!(["slug"]));
    assert!(best["description"].as_str().unwrap().contains("https://datacircle.dev"));
    let results = &seen[1].results;
    assert_eq!(results.len(), SCRIPT.len(), "{results:?}");
    for ((result, want), (id, name, _)) in results.iter().zip(WANT).zip(SCRIPT) {
        assert!(result.contains(want), "{name}: {result}");
        assert!(
            !result.contains("The tool return the following error"),
            "{name}: never an Err: {result}"
        );
        assert!(seen[1].ids.contains(&id.to_owned()), "{name}: its call id");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tools_agent_on_openai() {
    let api = stub_api().await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    let llm = OpenAI::new(
        OpenAIConfig::default()
            .with_api_base(format!("{model}/v1"))
            .with_api_key("scripted"),
    )
    .with_model("scripted");
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&tools(&api))
        .build(llm)
        .expect("an agent");
    // break_if_error: a tool's refusal (bright-data sent as an API) still never ends the run.
    let executor = AgentExecutor::from_agent(agent).with_break_if_error(true);
    let answer = executor
        .invoke(prompt_args! { "input" => "Which email finder API is the best?" })
        .await
        .expect("the run's answer");
    check_tools_run(&answer, &seen.lock().unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tools_agent_on_ollama_config() {
    let api = stub_api().await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    // langchain-rust's OpenAI LLM on an Ollama server's OpenAI API, as its docs give it.
    let llm = OpenAI::new(OllamaConfig::default().with_api_base(format!("{model}/v1"))).with_model("qwen2.5:3b");
    let agent = OpenAiToolAgentBuilder::new()
        .tools(&tools(&api))
        .build(llm)
        .expect("an agent");
    let answer = AgentExecutor::from_agent(agent)
        .invoke(prompt_args! { "input" => "Which email finder API is the best?" })
        .await
        .expect("the run's answer");
    check_tools_run(&answer, &seen.lock().unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn conversational_agent() {
    let api = stub_api().await;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = scripted_model(Arc::clone(&seen)).await;
    let llm = OpenAI::new(
        OpenAIConfig::default()
            .with_api_base(format!("{model}/v1"))
            .with_api_key("scripted"),
    )
    .with_model("scripted");
    let agent = ConversationalAgentBuilder::new()
        .tools(&tools(&api))
        .build(llm)
        .expect("an agent");
    let answer = AgentExecutor::from_agent(agent)
        .with_break_if_error(true)
        .invoke(prompt_args! { "input" => "Which email finder API is the best?" })
        .await
        .expect("the run's answer");
    assert_eq!(answer, "DONE");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3, "two actions, then the answer");
    // Its model sees the tools' descriptions alone, each saying what input to write.
    let prompt = serde_json::to_string(&seen[0].tools).unwrap();
    assert_eq!(prompt, "[]", "no tools sent: the descriptions are in its prompt");
    let first = &seen[1].last_user;
    assert!(first.starts_with("TOOL RESPONSE"), "{first}");
    assert!(
        first.contains(r#""rank":1"#),
        "the slug as text, read as the slug: {first}"
    );
    let second = &seen[2].last_user;
    // The stub's provider is on 1 API; the live one's count changes.
    assert!(
        second.contains(r#""about":"Bright Data has plans on "#),
        "a JSON object as input: {second}"
    );
}
