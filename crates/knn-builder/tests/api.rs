//! The HTTP API against the service's own answers,
//! `tests/data/routes.json`, recorded by `tools/oracle/routes.py`; its
//! Basic Auth; its metrics page, and what it counts of the requests and
//! of jobs that fail without an S3; and, against LocalStack (ignored by
//! default, as the pipeline's tests are), a job's life through it. The
//! cases knn-builder answers differently are listed in `DIVERGENT`, each
//! with why.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test crate"
)]

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::{S3, ids, le_ids};
use knn_builder::FakeBuilder;
use knn_builder::api;
use knn_builder::config::Credentials;
use knn_builder::cost::CpuThreads;
use knn_builder::memory::{GpuMeter, Pace, Reading};
use knn_builder::service::{Device, Service, Settings};
use knn_gpu::Cores;
use knn_store::{Store, Transfers};
use serde_json::{Value, json};
use tower::ServiceExt as _;

const ROUTES: &str = include_str!("data/routes.json");

/// The headers the oracle records.
const HEADERS: [&str; 4] = ["content-type", "allow", "location", "www-authenticate"];

/// Cases knn-builder answers otherwise than the service, with its status
/// and body:
///
/// - The same job id with other parameters is a conflict, 409; the
///   service compares only the path and tenant the id is made of, and
///   answers with the job held.
/// - FastAPI's documentation is not served.
const DIVERGENT: [(&str, u16, &str); 3] = [
    (
        "build, same path, other parameters",
        409,
        r#"{"detail":"Job 96c423eb32079f67c20f0ec969f6eef553e3cef4a79c92979e1f7a542218c58f with vector path segments/_0_target_field.knnvec is already held with other parameters"}"#,
    ),
    ("docs", 404, r#"{"detail":"Not Found"}"#),
    ("openapi", 404, r#"{"detail":"Not Found"}"#),
];

/// An answer: its status, the recorded headers it has, and its body.
#[derive(Debug, PartialEq)]
struct Answer {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

/// Sends a request to `router`, as the oracle's client sends it, with the
/// `Host` it names.
async fn send(
    router: &api::App,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> Answer {
    let mut request = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "testserver");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let request = request.body(Body::from(body.to_owned())).unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let headers = HEADERS
        .iter()
        .filter_map(|name| {
            let value = response.headers().get(*name)?;
            Some(((*name).to_owned(), value.to_str().unwrap().to_owned()))
        })
        .collect();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    Answer {
        status,
        headers,
        body: String::from_utf8(body.to_vec()).unwrap(),
    }
}

/// A store on an S3 that is not there: jobs taken through it fail in the
/// background, which these tests do not look at.
async fn nowhere() -> Store {
    let mut settings = knn_store::Settings::from_env();
    settings.endpoint_url = Some("http://127.0.0.1:9".into());
    settings.region = Some("us-east-1".into());
    Store::new(&settings, Transfers::default()).await
}

fn service(store: Store, builder: FakeBuilder, settings: Settings) -> Arc<Service> {
    Arc::new(Service::start(store, builder, settings))
}

#[tokio::test(flavor = "multi_thread")]
async fn answers_as_the_service_does() {
    let table: Value = serde_json::from_str(ROUTES).unwrap();
    let cases = table["cases"].as_array().unwrap();
    assert!(cases.len() >= 30, "{} cases", cases.len());
    let service = service(
        nowhere().await,
        FakeBuilder::new(Duration::ZERO),
        Settings::default(),
    );
    let router = api::app(service, None);
    let mut divergent = 0;
    for case in cases {
        let name = case["case"].as_str().unwrap();
        let headers: Vec<(&str, &str)> = case["headers"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str().unwrap()))
            .collect();
        let answer = send(
            &router,
            case["method"].as_str().unwrap(),
            case["path"].as_str().unwrap(),
            &headers,
            case["body"].as_str().unwrap_or_default(),
        )
        .await;
        if let Some((_, status, body)) = DIVERGENT.iter().find(|(n, ..)| *n == name) {
            divergent += 1;
            assert_eq!(
                (answer.status, answer.body.as_str()),
                (*status, *body),
                "{name}"
            );
            assert_ne!(
                u64::from(answer.status),
                case["status"],
                "{name}: answered as the service does"
            );
            continue;
        }
        let headers: Vec<(String, String)> = case["response_headers"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_owned()))
            .collect();
        // Here the jobs listed run, against an S3 that is not there, where
        // the oracle's never start; the list's body is checked against the
        // oracle's own listing in `api.rs`.
        let answer = if name == "jobs" {
            Answer {
                body: case["response_body"].as_str().unwrap().to_owned(),
                ..answer
            }
        } else {
            answer
        };
        let want = Answer {
            status: u16::try_from(case["status"].as_u64().unwrap()).unwrap(),
            headers: HEADERS
                .iter()
                .filter_map(|h| headers.iter().find(|(k, _)| k == h).cloned())
                .collect(),
            body: case["response_body"].as_str().unwrap().to_owned(),
        };
        assert_eq!(answer, want, "{name}");
    }
    assert_eq!(
        divergent,
        DIVERGENT.len(),
        "every divergent case is in the table"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn asks_for_basic_auth_when_it_is_set() {
    let credentials = Credentials {
        username: "admin".into(),
        password: "s3cret:x".into(),
    };
    let service = service(
        nowhere().await,
        FakeBuilder::new(Duration::ZERO),
        Settings::default(),
    );
    let router = api::app(service, Some(credentials));
    let challenge = ("www-authenticate".to_owned(), "Basic".to_owned());
    let refused = |message: &str| Answer {
        status: 401,
        headers: vec![
            ("content-type".to_owned(), "application/json".to_owned()),
            challenge.clone(),
        ],
        body: format!(r#"{{"detail":"{message}"}}"#),
    };
    // admin:s3cret:x, admin:wrong, and admin with no colon.
    let right = "Basic YWRtaW46czNjcmV0Ong=";
    for (authorization, answer) in [
        (None, refused("Not authenticated")),
        (
            Some("Bearer YWRtaW46czNjcmV0Ong="),
            refused("Not authenticated"),
        ),
        (
            Some("Basic !!!"),
            refused("Invalid authentication credentials"),
        ),
        (
            Some("Basic YWRtaW4="),
            refused("Invalid authentication credentials"),
        ),
        // The password with more after it, and the username.
        (
            Some("Basic YWRtaW46czNjcmV0Onh0cmE="),
            refused("Incorrect username or password"),
        ),
        (
            Some("Basic YWRtaW5YOnMzY3JldDp4"),
            refused("Incorrect username or password"),
        ),
        (
            Some("Basic YWRtaW46d3Jvbmc="),
            refused("Incorrect username or password"),
        ),
    ] {
        let headers: Vec<(&str, &str)> = authorization
            .map(|a| ("authorization", a))
            .into_iter()
            .collect();
        for (method, path) in [
            ("GET", "/_status/abc"),
            ("POST", "/_build"),
            ("GET", "/_jobs"),
            ("GET", "/metrics"),
        ] {
            assert_eq!(
                send(&router, method, path, &headers, "").await,
                answer,
                "{authorization:?} {path}"
            );
        }
        // The heart beat stays open, whatever the header.
        let beat = send(&router, "GET", "/_heart_beat", &headers, "").await;
        assert_eq!(beat.status, 200, "{authorization:?}");
    }
    let ok = send(&router, "GET", "/_jobs", &[("authorization", right)], "").await;
    assert_eq!((ok.status, ok.body.as_str()), (200, r#""{}""#));
    // Any case of the scheme.
    let ok = send(
        &router,
        "GET",
        "/_jobs",
        &[("authorization", "basic YWRtaW46czNjcmV0Ong=")],
        "",
    )
    .await;
    assert_eq!(ok.status, 200);
    let missing = send(
        &router,
        "GET",
        "/_status/abc",
        &[("authorization", right)],
        "",
    )
    .await;
    assert_eq!(
        (missing.status, missing.body.as_str()),
        (404, r#"{"detail":"Job not found"}"#)
    );
}

/// With a GPU meter, the page has the GPU's memory once it is read.
#[tokio::test(flavor = "multi_thread")]
async fn serves_the_gpu_memory_its_meter_reads() {
    let read = || {
        Some(Reading {
            total: 8 << 30,
            free: 6 << 30,
        })
    };
    let every_ms = Pace {
        idle: Duration::from_millis(1),
        building: Duration::from_millis(1),
    };
    let meter = GpuMeter::start(read, every_ms).unwrap();
    let service = Service::start(
        nowhere().await,
        FakeBuilder::new(Duration::ZERO),
        Settings::default(),
    );
    let router = api::app(Arc::new(service.with_gpu_meter(meter)), None);
    let start = Instant::now();
    let page = loop {
        let page = scrape(&router).await;
        if page.contains("knn_builder_gpu_memory") {
            break page;
        }
        assert!(start.elapsed() < Duration::from_secs(5), "never read");
        tokio::time::sleep(Duration::from_millis(1)).await;
    };
    for (series, bytes) in [
        ("knn_builder_gpu_memory_total_bytes", 8 << 30),
        ("knn_builder_gpu_memory_free_bytes", 6 << 30),
        // No build yet.
        ("knn_builder_gpu_memory_last_build_peak_bytes", 0_u64),
    ] {
        #[expect(clippy::cast_precision_loss, reason = "exact below 2^53")]
        let bytes = bytes as f64;
        assert_eq!(value(&page, series), Some(bytes), "{series}");
    }
}

/// Requests refused for their credentials are counted as any other, the
/// scrape's own among them.
#[tokio::test(flavor = "multi_thread")]
async fn counts_the_requests_it_refuses_for_credentials() {
    let credentials = Credentials {
        username: "admin".into(),
        password: "s3cret:x".into(),
    };
    let service = service(
        nowhere().await,
        FakeBuilder::new(Duration::ZERO),
        Settings::default(),
    );
    let router = api::app(service, Some(credentials));
    let right = [("authorization", "Basic YWRtaW46czNjcmV0Ong=")];
    for path in ["/metrics", "/_jobs", "/metrics"] {
        assert_eq!(send(&router, "GET", path, &[], "").await.status, 401);
    }
    assert_eq!(
        send(&router, "GET", "/_heart_beat", &[], "").await.status,
        200
    );
    let page = send(&router, "GET", "/metrics", &right, "").await;
    assert_eq!(page.status, 200);
    for (series, count) in [
        (
            r#"knn_builder_http_requests_total{route="metrics",code="401"}"#,
            Some(2.0),
        ),
        (
            r#"knn_builder_http_requests_total{route="jobs",code="401"}"#,
            Some(1.0),
        ),
        (
            r#"knn_builder_http_requests_total{route="heart_beat",code="200"}"#,
            Some(1.0),
        ),
        // Counted once answered: not on its own page.
        (
            r#"knn_builder_http_requests_total{route="metrics",code="200"}"#,
            None,
        ),
    ] {
        assert_eq!(value(&page.body, series), count, "{series}");
    }
}

/// The value of `series`, its name and labels as the page writes them.
fn value(page: &str, series: &str) -> Option<f64> {
    page.lines().find_map(|line| {
        let (name, value) = line.rsplit_once(' ')?;
        (name == series).then(|| value.parse().unwrap())
    })
}

async fn scrape(router: &api::App) -> String {
    let page = send(router, "GET", "/metrics", &[], "").await;
    assert_eq!(page.status, 200, "{}", page.body);
    page.body
}

#[tokio::test(flavor = "multi_thread")]
async fn serves_its_metrics_on_get_only() {
    let router = api::app(
        service(
            nowhere().await,
            FakeBuilder::new(Duration::ZERO),
            Settings::default(),
        ),
        None,
    );
    let page = send(&router, "GET", "/metrics", &[], "").await;
    assert_eq!(
        (page.status, page.headers.as_slice()),
        (
            200,
            &[(
                "content-type".to_owned(),
                api::METRICS_CONTENT_TYPE.to_owned()
            )][..]
        )
    );
    let version = env!("CARGO_PKG_VERSION");
    let info = format!(r#"knn_builder_build_info{{version="{version}"}}"#);
    assert_eq!(value(&page.body, &info), Some(1.0));
    // An idle service: nothing counted, nothing in flight.
    assert_eq!(value(&page.body, "knn_builder_jobs_held"), Some(0.0));
    assert_eq!(
        value(&page.body, "knn_builder_jobs_held_limit"),
        Some(10_000.0)
    );
    assert_eq!(value(&page.body, "knn_builder_drain_seconds"), Some(0.0));
    assert_eq!(
        value(&page.body, "knn_builder_host_budget_bytes"),
        Some(f64::from(30_517_u32 * 1024) * 1024.0)
    );
    assert_eq!(
        value(&page.body, "knn_builder_host_budget_used_bytes"),
        Some(0.0)
    );
    assert!(value(&page.body, "process_start_time_seconds").unwrap() > 1.7e9);
    // Read where `/proc` gives it.
    let resident = value(&page.body, "process_resident_memory_bytes");
    assert_eq!(
        resident.is_some_and(|bytes| bytes > 0.0),
        cfg!(target_os = "linux")
    );
    // No GPU to read.
    assert!(!page.body.contains("knn_builder_gpu_memory"));
    for method in ["POST", "HEAD", "PUT"] {
        let answer = send(&router, method, "/metrics", &[], "").await;
        assert_eq!(answer.status, 405, "{method}");
        assert!(
            answer
                .headers
                .contains(&("allow".to_owned(), "GET".to_owned()))
        );
    }
    let slash = send(&router, "GET", "/metrics/", &[], "").await;
    assert_eq!(slash.status, 307);
    assert!(slash.headers.contains(&(
        "location".to_owned(),
        "http://testserver/metrics".to_owned()
    )));
    let page = scrape(&router).await;
    for (series, count) in [
        (
            r#"knn_builder_http_requests_total{route="metrics",code="200"}"#,
            1.0,
        ),
        (
            r#"knn_builder_http_requests_total{route="metrics",code="405"}"#,
            3.0,
        ),
        (
            r#"knn_builder_http_requests_total{route="other",code="307"}"#,
            1.0,
        ),
    ] {
        assert_eq!(value(&page, series), Some(count), "{series}");
    }
}

/// A small request for the segment `name`, in a bucket on no S3.
fn small_body(name: &str) -> Value {
    json!({
        "container_name": "bucket",
        "vector_path": format!("{name}/_0_vectors.knnvec"),
        "doc_id_path": format!("{name}/_0_vectors.knndid"),
        "dimension": 16,
        "doc_count": 600,
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn counts_each_answer_and_each_end_once() {
    let settings = Settings {
        max_jobs: 3,
        ..Settings::default()
    };
    let router = api::app(
        service(nowhere().await, FakeBuilder::new(Duration::ZERO), settings),
        None,
    );
    let first = small_body("first");
    let mut other = first.clone();
    other["dimension"] = json!(8);
    let mut invalid = first.clone();
    invalid["doc_count"] = json!(4);
    let mut no_build = small_body("no-build");
    no_build["index_parameters"] = json!({"algorithm_parameters": {"m": -1}});
    let mut job_ids = Vec::new();
    for (body, status) in [
        (&first, 200),
        // A retry, a conflict and a body refused.
        (&first, 200),
        (&other, 409),
        (&invalid, 422),
        // Taken, and failed at once.
        (&no_build, 200),
        (&small_body("second"), 200),
        // A fourth job, with three held.
        (&small_body("third"), 507),
    ] {
        let answer = post(&router, body).await;
        assert_eq!(answer.status, status, "{body}: {}", answer.body);
        if status == 200 {
            let id = serde_json::from_str::<Value>(&answer.body).unwrap()["job_id"].clone();
            job_ids.push(id.as_str().unwrap().to_owned());
        }
    }
    // With no S3, the two that download fail there.
    for job_id in &job_ids {
        assert_eq!(
            ended(&router, job_id).await["task_status"],
            "FAILED_INDEX_BUILD"
        );
    }
    let page = scrape(&router).await;
    let answers = [
        ("accepted", 3.0),
        ("held", 1.0),
        ("invalid", 1.0),
        ("conflict", 1.0),
        ("store_full", 1.0),
        ("too_large", 0.0),
        ("late", 0.0),
        ("cpu_sooner", 0.0),
    ];
    for (result, count) in answers {
        let series = format!(r#"knn_builder_build_requests_total{{result="{result}"}}"#);
        assert_eq!(value(&page, &series), Some(count), "{series}");
    }
    for (outcome, count) in [
        ("download_failed", 2.0),
        ("bad_parameters", 1.0),
        ("completed", 0.0),
        ("canceled", 0.0),
    ] {
        let series = format!(r#"knn_builder_jobs_ended_total{{outcome="{outcome}"}}"#);
        assert_eq!(value(&page, &series), Some(count), "{series}");
    }
    for (code, count) in [(200, 4.0), (409, 1.0), (422, 1.0), (507, 1.0)] {
        let series = format!(r#"knn_builder_http_requests_total{{route="build",code="{code}"}}"#);
        assert_eq!(value(&page, &series), Some(count), "{series}");
    }
    // Ended, so held until the TTL, and nothing in flight.
    assert_eq!(value(&page, "knn_builder_jobs_held"), Some(3.0));
    assert_eq!(value(&page, "knn_builder_jobs_held_limit"), Some(3.0));
    let queued = r#"knn_builder_jobs_in_flight{stage="queued"}"#;
    assert_eq!(value(&page, queued), Some(0.0));
    assert_eq!(
        value(&page, "knn_builder_host_budget_used_bytes"),
        Some(0.0)
    );
    assert_eq!(value(&page, "knn_builder_drain_seconds"), Some(0.0));
    // No job stored an index: no times, and nothing learned.
    assert_eq!(value(&page, "knn_builder_job_seconds_count"), Some(0.0));
    let ratio = r#"knn_builder_stage_model_ratio{stage="build"}"#;
    assert_eq!(value(&page, ratio), Some(1.0));
}

/// The request k-NN would send for the segment `name`.
fn build_body(s3: &S3, name: &str) -> Value {
    json!({
        "container_name": s3.bucket,
        "vector_path": format!("{name}/_0_vectors.knnvec"),
        "doc_id_path": format!("{name}/_0_vectors.knndid"),
        "dimension": 16,
        "doc_count": 600,
    })
}

async fn put_inputs(s3: &S3, body: &Value) {
    let values =
        (0..600 * 16_u32).flat_map(|i| f32::from(u16::try_from(i % 997).unwrap()).to_le_bytes());
    s3.put(
        body["vector_path"].as_str().unwrap(),
        values.collect(),
        None,
    )
    .await;
    s3.put(
        body["doc_id_path"].as_str().unwrap(),
        le_ids(&ids(600)),
        None,
    )
    .await;
}

async fn post(router: &api::App, body: &Value) -> Answer {
    send(
        router,
        "POST",
        "/_build",
        &[("content-type", "application/json")],
        &body.to_string(),
    )
    .await
}

/// A request for 1M x 768 fp32 vectors: about half a minute to build,
/// and about 790 MiB of device memory at its peak.
fn large_body() -> Value {
    json!({
        "container_name": "bucket",
        "vector_path": "large/_0_vectors.knnvec",
        "doc_id_path": "large/_0_vectors.knndid",
        "dimension": 768,
        "doc_count": 1_000_000,
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn refuses_a_job_it_cannot_build_in_time_or_memory() {
    // The GPU's memory is checked first, and refused with the service's
    // message.
    let small_gpu = Settings {
        client_timeout: Duration::from_secs(10),
        device: Some(Device {
            free_memory: 512 << 20,
            cores: Cores::RTX_4070_LAPTOP,
            workspace: knn_gpu::SearchPlan::MOST_WORKSPACE,
        }),
        ..Settings::default()
    };
    let router = api::app(
        service(nowhere().await, FakeBuilder::new(Duration::ZERO), small_gpu),
        None,
    );
    let answer = post(&router, &large_body()).await;
    assert_eq!(answer.status, 507, "{}", answer.body);
    let detail = serde_json::from_str::<Value>(&answer.body).unwrap()["detail"].clone();
    assert!(
        detail
            .as_str()
            .unwrap()
            .starts_with("Insufficient available resources to process job "),
        "{detail}"
    );
    let page = scrape(&router).await;
    let too_large = r#"knn_builder_build_requests_total{result="too_large"}"#;
    assert_eq!(value(&page, too_large), Some(1.0));
    // With all the memory it asks for, a build no search kernel runs: in
    // inner product, past 12,672 dimensions none fits a block of the 4070.
    let any_memory = Settings {
        device: Some(Device {
            free_memory: u64::MAX,
            cores: Cores::RTX_4070_LAPTOP,
            workspace: knn_gpu::SearchPlan::MOST_WORKSPACE,
        }),
        ..Settings::default()
    };
    let router = api::app(
        service(
            nowhere().await,
            FakeBuilder::new(Duration::ZERO),
            any_memory,
        ),
        None,
    );
    let mut no_kernel = small_body("no-kernel");
    no_kernel["dimension"] = json!(12_676);
    no_kernel["index_parameters"] = json!({"space_type": "innerproduct"});
    let answer = post(&router, &no_kernel).await;
    assert_eq!(answer.status, 507, "{}", answer.body);
    let page = scrape(&router).await;
    assert_eq!(value(&page, too_large), Some(1.0));
    // With the memory, the data node's 10 s timeout refuses it.
    let short = Settings {
        client_timeout: Duration::from_secs(10),
        ..Settings::default()
    };
    let router = api::app(
        service(nowhere().await, FakeBuilder::new(Duration::ZERO), short),
        None,
    );
    let answer = post(&router, &large_body()).await;
    assert_eq!(answer.status, 507, "{}", answer.body);
    let detail = serde_json::from_str::<Value>(&answer.body).unwrap()["detail"].clone();
    assert!(
        detail
            .as_str()
            .unwrap()
            .ends_with("past the data node's timeout of 10 s"),
        "{detail}"
    );
    // Refused, it is not held: no job is listed.
    let jobs = send(&router, "GET", "/_jobs", &[], "").await;
    assert_eq!(jobs.status, 200);
    assert_eq!(jobs.body, r#""{}""#);
    let status = send(&router, "GET", "/_status/0123abc", &[], "").await;
    assert_eq!(status.status, 404);
    let page = scrape(&router).await;
    for (result, count) in [("late", 1.0), ("too_large", 0.0), ("accepted", 0.0)] {
        let series = format!(r#"knn_builder_build_requests_total{{result="{result}"}}"#);
        assert_eq!(value(&page, &series), Some(count), "{series}");
    }
    // A data node on four threads builds a small segment before its first
    // poll would see the job ended.
    let cpu = Settings {
        cpu_build: Some(CpuThreads::Four),
        ..Settings::default()
    };
    let router = api::app(
        service(nowhere().await, FakeBuilder::new(Duration::ZERO), cpu),
        None,
    );
    let answer = post(&router, &small_body("small")).await;
    assert_eq!(answer.status, 507, "{}", answer.body);
    let page = scrape(&router).await;
    let cpu_sooner = r#"knn_builder_build_requests_total{result="cpu_sooner"}"#;
    assert_eq!(value(&page, cpu_sooner), Some(1.0));
}

/// The status of `job_id` once it is no longer running.
async fn ended(router: &api::App, job_id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let answer = send(router, "GET", &format!("/_status/{job_id}"), &[], "").await;
        assert_eq!(answer.status, 200, "{}", answer.body);
        let status: Value = serde_json::from_str(&answer.body).unwrap();
        if status["task_status"] != "RUNNING_INDEX_BUILD" {
            return status;
        }
        assert!(Instant::now() < deadline, "job {job_id} still running");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs LocalStack"]
async fn builds_a_job_through_the_api() {
    let s3 = S3::new("api-build").await;
    let body = build_body(&s3, "api");
    put_inputs(&s3, &body).await;
    let builder = FakeBuilder::new(Duration::from_millis(300));
    let router = api::app(
        service(s3.store.clone(), builder.clone(), Settings::default()),
        None,
    );

    let first = post(&router, &body).await;
    assert_eq!(first.status, 200, "{}", first.body);
    let job_id = serde_json::from_str::<Value>(&first.body).unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_owned();
    // A retry gets the same job; the same path with other parameters, 409.
    assert_eq!(post(&router, &body).await, first);
    let mut other = body.clone();
    other["dimension"] = json!(8);
    let conflict = post(&router, &other).await;
    assert_eq!(conflict.status, 409, "{}", conflict.body);
    // Invalid, 422.
    let mut invalid = body.clone();
    invalid["doc_count"] = json!(4);
    assert_eq!(post(&router, &invalid).await.status, 422);

    let running = send(&router, "GET", &format!("/_status/{job_id}"), &[], "").await;
    assert_eq!(
        running.body,
        r#"{"task_status":"RUNNING_INDEX_BUILD","file_name":null,"error_message":null}"#
    );
    assert_eq!(
        ended(&router, &job_id).await,
        json!({
            "task_status": "COMPLETED_INDEX_BUILD",
            "file_name": "_0_vectors.faiss",
            "error_message": null,
        })
    );
    assert!(s3.get("api/_0_vectors.faiss").await.is_some());
    assert_eq!(builder.builds(), 1);
    let missing = send(&router, "GET", "/_status/0123abc", &[], "").await;
    assert_eq!(
        (missing.status, missing.body.as_str()),
        (404, r#"{"detail":"Job not found"}"#)
    );
    s3.remove().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs LocalStack"]
async fn answers_for_a_running_job_past_its_ttl() {
    let s3 = S3::new("api-ttl").await;
    let body = build_body(&s3, "ttl");
    put_inputs(&s3, &body).await;
    let ttl = Duration::from_millis(100);
    let settings = Settings {
        ttl,
        ..Settings::default()
    };
    let router = api::app(
        service(
            s3.store.clone(),
            FakeBuilder::new(Duration::from_millis(600)),
            settings,
        ),
        None,
    );
    let job_id = serde_json::from_str::<Value>(&post(&router, &body).await.body).unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_owned();
    tokio::time::sleep(ttl * 3).await;
    let status = send(&router, "GET", &format!("/_status/{job_id}"), &[], "").await;
    assert_eq!(status.status, 200);
    assert!(
        status.body.contains("RUNNING_INDEX_BUILD"),
        "{}",
        status.body
    );
    assert_eq!(
        ended(&router, &job_id).await["task_status"],
        "COMPLETED_INDEX_BUILD"
    );
    tokio::time::sleep(ttl * 2).await;
    let expired = send(&router, "GET", &format!("/_status/{job_id}"), &[], "").await;
    assert_eq!(expired.status, StatusCode::NOT_FOUND.as_u16());
    s3.remove().await;
}
