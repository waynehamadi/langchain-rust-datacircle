//! The four tools as langchain-rust takes them: their definitions as its agents read them, each call by name with the
//! input a model wrote (a JSON object, or text from the agents that show only descriptions), and the same through the
//! Tool trait's own call, as AgentExecutor makes it. On a stub of the API on 127.0.0.1: its answers, its failures (404,
//! 400, 429, 502, HTML, down, a timeout) and what the model reads of each. `DATACIRCLE_LIVE=1` calls the API itself too.

mod common;

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use common::{Answer, Request, closed_address, serve};
use langchain_rust::{schemas::FunctionDefinition, tools::Tool};
use langchain_rust_datacircle::{BestPlansArgs, Datacircle, NAMES, ProviderArgs};
use serde_json::{Value, json};

async fn stub(paths: Arc<Mutex<Vec<String>>>) -> String {
    let tries = Arc::new(AtomicUsize::new(0));
    serve(move |request: Request| {
        let (paths, tries) = (Arc::clone(&paths), Arc::clone(&tries));
        async move {
            paths.lock().unwrap().push(request.target.clone());
            let api = request.query("api").unwrap_or_default();
            let query = request.query("query").unwrap_or_default();
            match request.path() {
                "/apis" => Answer::json(
                    200,
                    r#"[{"api":"Employee profile","slug":"linkedin-profile","plans":4,"sheetPage":"s","best":null},{"api":"Employee email","slug":"email-finder","plans":3,"providers":2,"best":{"provider":"A","plan":"P","score":70.5,"perThousand":1.5}}]"#,
                ),
                "/apis/email-finder/best" => Answer::json(
                    200,
                    r#"{"api":"Employee email","slug":"email-finder","sheetPage":"s","bestPage":null,"total":3,"plans":[{"provider":"A","rank":1,"score":70.5,"perThousand":1.5,"terms":"long","website":null}]}"#,
                ),
                "/plans" if ["Bright Data", "bright-data", "Email-finder", "employee email"].contains(&api.as_str()) => {
                    Answer::json(400, r#"{"error":"api must be one of: Employee email"}"#)
                }
                "/plans" if query.contains('-') => Answer::json(200, r#"{"total":0,"offset":0,"plans":[]}"#),
                "/plans" => Answer::json(
                    200,
                    r#"{"total":1,"offset":0,"plans":[{"provider":"Bright Data","rank":2,"pay":49.99,"page":"p"}]}"#,
                ),
                // As the API answers plans=best: each API's best plan alone, and how many it has there.
                "/providers/bright-data" if request.query("plans").as_deref() == Some("best") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"planCount":1,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/bright-data" if request.query("plans").as_deref() == Some("none") => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","apis":[{"api":"Employee email","rank":4,"planCount":2}]}"#,
                ),
                // An API's entry with no plans key, as plans=none gives it.
                "/providers/bare" => Answer::json(
                    200,
                    r#"{"provider":"Bare","apis":[{"api":"Employee email","rank":2,"planCount":5}]}"#,
                ),
                "/providers/bright-data" => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","slug":"bright-data","website":null,"apis":[{"api":"Employee profile","slug":"linkedin-profile","rank":null,"plans":[{"plan":"C"}]},{"api":"Employee email","slug":"email-finder","rank":4,"plans":[{"plan":"B","rank":9},{"plan":"A","rank":4,"score":60}]}]}"#,
                ),
                "/providers/down" => Answer::status(502),
                "/providers/html" => Answer::status(200).header("Content-Type", "text/html"),
                "/providers/slow" => Answer::json(200, "{}").after(Duration::from_secs(5)),
                "/providers/busy" => {
                    if tries.fetch_add(1, Ordering::SeqCst) % 2 == 0 {
                        Answer::json(429, r#"{"error":"too many calls"}"#).header("Retry-After", "1")
                    } else {
                        Answer::json(200, r#"{"provider":"Busy","apis":[]}"#)
                    }
                }
                "/providers/full" => Answer::json(429, r#"{"error":"60 calls a minute at most"}"#).header("Retry-After", "1"),
                path if path.starts_with("/apis/") => Answer::json(404, r#"{"error":"no API has the slug nope"}"#),
                _ => Answer::json(404, r#"{"error":"no provider has the slug nope"}"#),
            }
        }
    })
    .await
}

fn datacircle(base: &str) -> Datacircle {
    Datacircle::builder()
        .base_url(base)
        .timeout(Duration::from_secs(2))
        .build()
}

/// A call's text as JSON.
async fn call(datacircle: &Datacircle, name: &str, input: &str) -> Value {
    let text = datacircle.call(name, input).await;
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("{name}: its text is JSON: {text}"))
}

/// The words of a call that gave no data.
async fn failure(datacircle: &Datacircle, name: &str, input: &str) -> String {
    let answer = call(datacircle, name, input).await;
    assert_eq!(answer.as_object().map(|object| object.len()), Some(1), "{answer}");
    answer["error"]
        .as_str()
        .unwrap_or_else(|| panic!("an error: {answer}"))
        .to_owned()
}

#[test]
fn definitions() {
    let tools = Datacircle::new().tools();
    assert_eq!(tools.len(), 4);
    for (tool, name) in tools.iter().zip(NAMES) {
        assert_eq!(tool.name(), name);
        assert!(tool.description().contains("https://datacircle.dev"), "{name}");
        assert!(
            tool.description().contains("Its input: "),
            "{name}: the input, for the agents that show no schema"
        );
        let schema = tool.parameters();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"].is_object());
        assert!(
            schema["properties"].get("input").is_none(),
            "its own arguments, not langchain-rust's default"
        );
        // As OpenAiToolAgentBuilder hands it to the LLM.
        let function = FunctionDefinition::from_langchain_tool(tool);
        assert_eq!(function.name, name);
        assert_eq!(function.parameters, schema);
    }
    let required = |i: usize| tools[i].parameters().get("required").cloned();
    assert_eq!(required(0), None);
    assert_eq!(required(1), Some(json!(["slug"])));
    assert_eq!(required(2), None);
    assert_eq!(required(3), Some(json!(["slug"])));
    assert!(Datacircle::new().tool("get_weather").is_none());
    assert_eq!(
        Datacircle::new().tool("datacircle_provider").unwrap().name(),
        "datacircle_provider"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls() {
    let paths = Arc::new(Mutex::new(Vec::new()));
    let base = stub(Arc::clone(&paths)).await;
    let datacircle = datacircle(&base);

    let apis = call(&datacircle, "datacircle_list_apis", r#"{"query": "email"}"#).await;
    assert_eq!(apis["total"], 1);
    assert_eq!(apis["apis"][0]["slug"], "email-finder");
    let all = call(&datacircle, "datacircle_list_apis", "").await;
    assert_eq!(all["total"], 2, "no input at all, as some models send");
    assert!(all["apis"][0].get("best").is_none(), "a best of null left out");
    let none = call(&datacircle, "datacircle_list_apis", r#"{"query": "Bright Data"}"#).await;
    assert!(none["note"].as_str().unwrap().contains("datacircle_search_plans"));

    let best = call(
        &datacircle,
        "datacircle_best_plans",
        r#"{"slug": "Email Finder", "limit": "2"}"#,
    )
    .await;
    assert_eq!(best["plans"][0]["provider"], "A");
    assert!(
        best["plans"][0].get("terms").is_none(),
        "only the keys that choose a plan"
    );
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/apis/email-finder/best?limit=2")
    );

    let named = call(&datacircle, "datacircle_search_plans", r#"{"api": "Bright Data"}"#).await;
    assert!(named["note"].as_str().unwrap().contains("No API is named"));
    let cased = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"api": "Email-finder", "sort": "price"}"#,
    )
    .await;
    assert_eq!(cased["total"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/plans?api=email-finder&sort=price")
    );
    let slug = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"query": "bright-data", "limit": null}"#,
    )
    .await;
    assert_eq!(slug["plans"][0]["provider"], "Bright Data");
    assert!(
        slug["note"]
            .as_str()
            .unwrap()
            .contains(r#"whose name holds "bright data""#)
    );
    assert_eq!(
        failure(
            &datacircle,
            "datacircle_search_plans",
            r#"{"api": "Bright Data", "query": "growth"}"#
        )
        .await,
        r#"No API is named "Bright Data". datacircle_list_apis gives every API's name and slug."#
    );

    let provider = call(&datacircle, "datacircle_provider", r#"{"slug": "Bright Data"}"#).await;
    assert_eq!(provider["apis"][0]["api"], "Employee email", "its best rank first");
    assert_eq!(provider["apis"][0]["best"]["plan"], "A");
    assert_eq!(provider["apis"][0]["plans"], 2, "its count from planCount");
    assert_eq!(provider["ranked"], 1);
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/providers/bright-data?plans=best"),
        "its best plans alone"
    );
    let bare = call(&datacircle, "datacircle_provider", r#"{"slug": "bare"}"#).await;
    assert_eq!(bare["apis"][0]["plans"], 5);
    assert!(bare["apis"][0].get("best").is_none(), "no plans key, no best");
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on 2 APIs")
    );

    // Text alone, as the agents that show only descriptions send it: the tool's main argument.
    assert_eq!(
        call(&datacircle, "datacircle_best_plans", "email-finder").await["plans"][0]["provider"],
        "A"
    );
    assert_eq!(
        call(&datacircle, "datacircle_best_plans", r#""Email Finder""#).await["slug"],
        "email-finder"
    );
    assert_eq!(call(&datacircle, "datacircle_provider", "Bright Data").await, provider);
    assert_eq!(
        call(&datacircle, "datacircle_list_apis", "email").await["apis"][0]["slug"],
        "email-finder"
    );
    let words = call(&datacircle, "datacircle_search_plans", "'bright data'").await;
    assert_eq!(words["plans"][0]["provider"], "Bright Data");
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/plans?query=bright+data")
    );

    // The same through the Tool trait, as AgentExecutor calls a tool: its input text in, Ok(text) out, a failure too.
    let tool = datacircle.tool("datacircle_provider").unwrap();
    let text = tool.call(r#"{"slug": "Bright Data"}"#).await.unwrap();
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), provider);
    let refused = tool
        .call("nope")
        .await
        .expect("a refusal is the model's to read, never an Err");
    assert!(
        refused.starts_with(r#"{"error":"no provider has the slug nope"#),
        "{refused}"
    );
    let tools = datacircle.tools();
    let best = tools[1].call(r#"{"slug":"email-finder","limit":2}"#).await.unwrap();
    assert!(best.contains(r#""provider":"A""#), "{best}");

    // The typed calls give the same.
    let typed = datacircle
        .provider(ProviderArgs {
            slug: Some("bright-data".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(typed, provider);

    // Failures, as the model reads them.
    let unknown = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "nope"}"#).await;
    assert!(
        unknown.starts_with("no API has the slug nope. datacircle_list_apis gives every API's slug."),
        "{unknown}"
    );
    assert_eq!(
        failure(&datacircle, "datacircle_best_plans", r#"{"slug": "Bright Data"}"#).await,
        "Bright Data is a provider, not an API: datacircle_provider with slug bright-data gives the APIs it sells, \
         datacircle_search_plans with its name as query its plans"
    );
    assert!(
        paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path == "/providers/bright-data?plans=none"),
        "its name alone, not its plans"
    );
    assert!(
        !paths
            .lock()
            .unwrap()
            .iter()
            .any(|path| path.starts_with("/providers/bright-data") && !path.contains("plans=")),
        "never every plan of a provider"
    );
    assert!(
        failure(&datacircle, "datacircle_best_plans", "{}")
            .await
            .starts_with("Give an API's slug")
    );
    assert!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "  "}"#)
            .await
            .starts_with("Give a provider's slug")
    );
    let unknown = failure(&datacircle, "datacircle_provider", r#"{"slug": "nope"}"#).await;
    assert!(unknown.ends_with("datacircle_search_plans with words of its name as query gives each plan's provider."));
    assert_eq!(
        failure(&datacircle, "datacircle_search_plans", r#"{"limit": [1]}"#).await,
        "datacircle_search_plans: a whole number"
    );
    for bad in ["[1]", "true", r#"{"query": "email""#] {
        assert_eq!(
            failure(&datacircle, "datacircle_list_apis", bad).await,
            r#"datacircle_list_apis takes its arguments as a JSON object, like {"limit": 3}"#,
            "{bad}"
        );
    }
    assert!(
        failure(&datacircle, "get_weather", "{}")
            .await
            .starts_with(r#"No Datacircle tool is named "get_weather""#)
    );
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "down"}"#).await,
        "Datacircle's API answered 502: try again later"
    );
    assert!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "html"}"#)
            .await
            .starts_with("Datacircle's API answered no JSON")
    );
    let started = Instant::now();
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "slow"}"#).await,
        "Datacircle's API did not answer in time: try again later"
    );
    assert!(started.elapsed() < Duration::from_secs(4));
    // One 429 waited for, as its Retry-After says; a second one given to the model.
    let started = Instant::now();
    assert_eq!(
        call(&datacircle, "datacircle_provider", r#"{"slug": "busy"}"#).await["provider"],
        "Busy"
    );
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(
        failure(&datacircle, "datacircle_provider", r#"{"slug": "full"}"#).await,
        "60 calls a minute at most"
    );
    let error = datacircle
        .provider(ProviderArgs {
            slug: Some("full".into()),
            limit: None,
        })
        .await
        .unwrap_err();
    assert_eq!(error.status(), Some(429));
    assert!(error.is_retryable());

    let down = Datacircle::builder().base_url(closed_address().await).build();
    assert!(
        failure(&down, "datacircle_list_apis", "{}")
            .await
            .starts_with("Datacircle's API could not be reached")
    );
}

/// Every call asks for a packed answer and reads it unpacked, by name and through the Tool trait: some of the API's
/// answers pass 10 MB whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gzip() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&asked);
    let base = serve(move |request: Request| {
        let seen = Arc::clone(&seen);
        async move {
            seen.lock().unwrap().push((request.target.clone(), request.gzip()));
            // 2,000 APIs: about 200 kB whole, a few kB packed.
            let many: Vec<String> = (0..2000)
                .map(|n| format!(r#"{{"api":"API {n}","slug":"api-{n}","plans":3,"sheetPage":"https://datacircle.dev/{n}"}}"#))
                .collect();
            match request.path() {
                "/apis" => Answer::json(200, format!("[{}]", many.join(","))),
                "/apis/email-finder/best" => Answer::json(
                    200,
                    r#"{"api":"Employee email","slug":"email-finder","plans":[{"provider":"A","rank":1}]}"#,
                ),
                "/plans" => Answer::json(200, r#"{"total":1,"plans":[{"provider":"Bright Data","rank":2}]}"#),
                _ => Answer::json(
                    200,
                    r#"{"provider":"Bright Data","apis":[{"api":"Employee email","rank":4,"planCount":2,"plans":[{"plan":"A","rank":4}]}]}"#,
                ),
            }
        }
    })
    .await;
    let datacircle = datacircle(&base);
    let apis = call(&datacircle, "datacircle_list_apis", "{}").await;
    assert_eq!(apis["total"], 2000);
    let best = call(&datacircle, "datacircle_best_plans", "email-finder").await;
    assert_eq!(best["plans"][0]["provider"], "A");
    let plans = call(&datacircle, "datacircle_search_plans", r#"{"query": "bright"}"#).await;
    assert_eq!(plans["plans"][0]["provider"], "Bright Data");
    let tool = datacircle.tool("datacircle_provider").unwrap();
    let provider: Value = serde_json::from_str(&tool.call("Bright Data").await.unwrap()).unwrap();
    assert_eq!(provider["apis"][0]["plans"], 2);
    let asked = asked.lock().unwrap().clone();
    assert_eq!(asked.len(), 4, "{asked:?}");
    assert!(asked.iter().all(|(_, gzip)| *gzip), "a call asked no gzip: {asked:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn live() {
    if std::env::var("DATACIRCLE_LIVE").as_deref() != Ok("1") {
        return;
    }
    let datacircle = Datacircle::new();
    let apis = call(
        &datacircle,
        "datacircle_list_apis",
        r#"{"query": "email finder", "limit": 3}"#,
    )
    .await;
    assert!(apis["total"].as_u64().unwrap() >= 1, "{apis}");
    let slug = apis["apis"][0]["slug"].as_str().unwrap().to_owned();
    let best = datacircle
        .best_plans(BestPlansArgs {
            slug: Some(slug.clone()),
            limit: Some(3),
        })
        .await
        .unwrap();
    assert_eq!(best["slug"], slug.as_str());
    assert!(best["plans"][0]["perThousand"].is_number(), "{best}");
    let plans = call(
        &datacircle,
        "datacircle_search_plans",
        r#"{"query": "bright data", "sort": "price", "limit": 3}"#,
    )
    .await;
    assert!(
        plans["plans"]
            .as_array()
            .unwrap()
            .iter()
            .all(|plan| plan["provider"] == "Bright Data"),
        "{plans}"
    );
    let provider = call(
        &datacircle,
        "datacircle_provider",
        r#"{"slug": "Bright Data", "limit": 3}"#,
    )
    .await;
    assert!(
        provider["about"]
            .as_str()
            .unwrap()
            .starts_with("Bright Data has plans on"),
        "{provider}"
    );
    let bright = call(
        &datacircle,
        "datacircle_provider",
        r#"{"slug": "bright-data", "limit": 2}"#,
    )
    .await;
    assert!(bright["total"].as_u64().unwrap_or(0) > 2, "{bright}");
    assert!(bright["apis"][0]["plans"].as_u64().unwrap_or(0) >= 1, "{bright}");
    assert!(bright["apis"][0]["best"]["plan"].is_string(), "{bright}");
    let wrong = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "bright data"}"#).await;
    assert!(wrong.starts_with("Bright Data is a provider, not an API"), "{wrong}");
    let unknown = failure(&datacircle, "datacircle_best_plans", r#"{"slug": "no-such-api"}"#).await;
    assert!(unknown.starts_with("no API has the slug no-such-api"), "{unknown}");
    println!(
        "live: {slug} best {} at ${}",
        best["plans"][0]["provider"], best["plans"][0]["perThousand"]
    );
}
