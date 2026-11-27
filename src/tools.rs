//! The four tools: each one's name, description and JSON schema, and a call by name with the input a model wrote.

use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use crate::{Error, client::Client, logic};

pub(crate) const LIST_APIS: &str = "datacircle_list_apis";
pub(crate) const BEST_PLANS: &str = "datacircle_best_plans";
pub(crate) const SEARCH_PLANS: &str = "datacircle_search_plans";
pub(crate) const PROVIDER: &str = "datacircle_provider";

/// Each tool's name and description, in the order the crate gives them. The last sentence of each is for the agents
/// that show a model the descriptions alone, never the schemas (langchain-rust's conversational and ReAct agents).
pub(crate) const ABOUT: [(&str, &str); 4] = [
    (
        LIST_APIS,
        "Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many plans and providers it has and its best plan. Call it for an API's slug you don't know: datacircle_best_plans takes a slug, like email-finder. A provider's plans are in datacircle_search_plans and datacircle_provider. Its input: words of the API's name, like email finder, or a JSON object like {\"query\": \"email\", \"limit\": 5}.",
    ),
    (
        BEST_PLANS,
        "Gives an API's plans best first by their score out of 100 on Datacircle's benchmark (https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page. It takes an API's slug, never a provider's: a provider's plans are in datacircle_search_plans. One provider may hold several of the best plans. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency. Its input: the API's slug, like email-finder, or a JSON object like {\"slug\": \"email-finder\", \"limit\": 3}.",
    ),
    (
        SEARCH_PLANS,
        "Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or plan name, sorted by score, provider or price. A provider's plans: its name as query, like bright data, and sort price for its cheapest. Gives how many were found and up to limit of them. perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency. Its input: words of a provider's or plan's name, like bright data, or a JSON object like {\"query\": \"bright data\", \"sort\": \"price\"}.",
    ),
    (
        PROVIDER,
        "Gives the APIs one provider sells and its rank on each on Datacircle's benchmark (https://datacircle.dev), with its best plan there, its best rank first. total counts the APIs it sells, ranked those where it has a rank (its place among the API's providers, 1 the best). Its input: the provider's name or slug, like Bright Data, or a JSON object like {\"slug\": \"bright-data\", \"limit\": 5}.",
    ),
];

fn text(about: &str) -> Value {
    json!({ "type": "string", "description": about })
}

fn count(low: i64, high: Option<i64>, default: i64, about: &str) -> Value {
    let mut field = json!({ "type": "integer", "minimum": low, "default": default, "description": about });
    if let Some(high) = high {
        field["maximum"] = json!(high);
    }
    field
}

fn object(properties: Value, required: &[&str]) -> Value {
    let mut schema = json!({ "type": "object", "properties": properties });
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    schema
}

/// A tool's arguments as a JSON schema.
pub(crate) fn parameters(name: &str) -> Value {
    match name {
        LIST_APIS => object(
            json!({
                "query": text("Words of the API's name or slug, like email or linkedin profile: the APIs that hold the most of them come first. The sheet's order when left out"),
                "limit": count(1, Some(200), 10, "How many APIs to give, 1 to 200. 10 when left out"),
            }),
            &[],
        ),
        BEST_PLANS => object(
            json!({
                "slug": text("The API's slug, like email-finder or linkedin-profile, as datacircle_list_apis gives it"),
                "limit": count(1, Some(50), 10, "How many plans to give, 1 to 50. 10 when left out"),
            }),
            &["slug"],
        ),
        SEARCH_PLANS => object(
            json!({
                "api": text("Only this API's plans: its name or slug, like email-finder. A provider's name goes in query, never here. Every API when left out"),
                "query": text("Words that must all appear in the provider's or plan's name, like bright data"),
                "sort": {
                    "type": "string",
                    "enum": ["score", "provider", "price"],
                    "default": "score",
                    "description": "score (best first, the default), provider (A to Z) or price ($ per 1,000, lowest first)",
                },
                "limit": count(1, Some(50), 10, "How many plans to give, 1 to 50. 10 when left out"),
                "offset": count(0, None, 0, "How many found plans to skip first. 0 when left out"),
            }),
            &[],
        ),
        _ => object(
            json!({
                "slug": text("The provider's slug, like bright-data, or its name, like Bright Data: the name is made a slug"),
                "limit": count(1, Some(200), 10, "How many of its APIs to give, its best rank first, 1 to 200. 10 when left out"),
            }),
            &["slug"],
        ),
    }
}

/// The argument a tool's input stands for when it is text alone, as the agents that see no schema send it.
fn main_argument(name: &str) -> &'static str {
    match name {
        BEST_PLANS | PROVIDER => "slug",
        _ => "query",
    }
}

/// A tool's input as a model wrote it: a JSON object of its arguments, as tool-calling models send them, or text,
/// as the agents that show only descriptions get it, which is the tool's main argument (an API's words or slug, a
/// provider's name). An empty input, `null` or `{}` is no argument.
pub(crate) fn input(name: &str, text: &str) -> Value {
    let text = text.trim();
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Null) => Value::Null,
        Ok(Value::String(inner)) => single(name, inner),
        Ok(Value::Number(number)) => single(name, number.to_string()),
        Ok(value) => value,
        Err(_) if text.is_empty() => Value::Null,
        // JSON cut short, or written wrong: told back as such, never searched for.
        Err(_) if text.starts_with(['{', '[']) => Value::String(text.to_owned()),
        // A ReAct agent's input keeps any quotes the model wrote around it.
        Err(_) => single(name, text.trim_matches(|c| c == '"' || c == '\'').to_owned()),
    }
}

fn single(name: &str, text: String) -> Value {
    let text = text.trim();
    if text.is_empty() {
        return Value::Null;
    }
    let mut args = Map::new();
    args.insert(main_argument(name).to_owned(), Value::String(text.to_owned()));
    Value::Object(args)
}

/// A model's arguments as one tool takes them: null is no argument, anything but a JSON object is told back as such.
fn args<T: DeserializeOwned + Default>(name: &str, arguments: &Value) -> Result<T, Error> {
    match arguments {
        Value::Null => Ok(T::default()),
        Value::Object(_) => {
            serde_json::from_value(arguments.clone()).map_err(|error| Error::Advice(format!("{name}: {error}")))
        }
        _ => Err(Error::Advice(format!(
            "{name} takes its arguments as a JSON object, like {{\"limit\": 3}}"
        ))),
    }
}

/// Runs the tool `name` with a model's arguments, a JSON object.
pub(crate) async fn call(client: &Client, name: &str, arguments: &Value) -> Result<Value, Error> {
    match name {
        LIST_APIS => logic::list_apis(client, args(name, arguments)?).await,
        BEST_PLANS => logic::best_plans(client, args(name, arguments)?).await,
        SEARCH_PLANS => logic::search_plans(client, args(name, arguments)?).await,
        PROVIDER => logic::provider(client, args(name, arguments)?).await,
        _ => Err(Error::Advice(format!(
            "No Datacircle tool is named {name:?}: its tools are {LIST_APIS}, {BEST_PLANS}, {SEARCH_PLANS} and {PROVIDER}"
        ))),
    }
}

/// What the model reads back: the answer's JSON, or `{"error": ...}` with what to send instead.
pub(crate) fn output(result: Result<Value, Error>) -> String {
    match result {
        Ok(answer) => answer.to_string(),
        Err(error) => json!({ "error": error.to_string() }).to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_as_each_agent_sends_it() {
        assert_eq!(
            input(BEST_PLANS, r#"{"slug": "email-finder"}"#),
            json!({"slug": "email-finder"})
        );
        assert_eq!(input(BEST_PLANS, " email-finder "), json!({"slug": "email-finder"}));
        assert_eq!(input(BEST_PLANS, r#""email-finder""#), json!({"slug": "email-finder"}));
        assert_eq!(input(PROVIDER, "'Bright Data'"), json!({"slug": "Bright Data"}));
        assert_eq!(input(LIST_APIS, "email finder"), json!({"query": "email finder"}));
        assert_eq!(input(SEARCH_PLANS, "bright data"), json!({"query": "bright data"}));
        assert_eq!(input(LIST_APIS, "7"), json!({"query": "7"}));
        for none in ["", "  ", "null", r#""""#] {
            assert_eq!(input(LIST_APIS, none), Value::Null, "{none:?}");
        }
        assert_eq!(input(LIST_APIS, "[1]"), json!([1]));
        assert_eq!(input(LIST_APIS, r#"{"query": "email""#), json!(r#"{"query": "email""#));
    }
}
