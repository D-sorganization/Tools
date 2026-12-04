use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

/// Python engine bridge — spawns Python subprocess for compute tasks.
///
/// The shared plot engine in `src/shared/python/plot_engine/` provides
/// PlotlyConverter.convert() which outputs Plotly.js JSON. This bridge
/// calls that converter from Rust so the React frontend can render
/// cross-platform plots.

#[derive(Debug, Serialize, Deserialize)]
#[allow(dead_code)]
struct PlotlyResult {
    data: serde_json::Value,
    layout: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize)]
#[allow(dead_code)]
struct TrendlineResult {
    trend_type: String,
    coefficients: Vec<f64>,
    equation: String,
    r_squared: f64,
}

/// Python module that reads one JSON request from stdin, so no caller string
/// is ever spliced into Python source (Tools #6209).
const BRIDGE_MODULE: &str = "data_processor.tauri_bridge";

/// Compute a plot specification through the Python engine.
///
/// Takes a PlotSpec JSON string, passes it to Python's PlotlyConverter,
/// and returns the Plotly.js-compatible JSON (data + layout).
#[tauri::command]
fn compute_plot(spec_json: String) -> Result<String, String> {
    run_python_bridge("compute_plot", json!({ "spec_json": spec_json }))
}

/// Compute a trendline through the Python engine.
///
/// Takes x/y data and trendline parameters, returns coefficients,
/// equation string, R² value, and prediction arrays.
#[tauri::command]
fn compute_trendline(
    x: Vec<f64>,
    y: Vec<f64>,
    trend_type: String,
    degree: Option<u32>,
) -> Result<String, String> {
    let args = json!({ "x": x, "y": y, "trend_type": trend_type, "degree": degree });
    run_python_bridge("compute_trendline", args)
}

/// Apply a filter through the Python engine.
///
/// Takes data and filter configuration, returns filtered data as JSON.
#[tauri::command]
fn apply_filter(data_json: String, filter_config_json: String) -> Result<String, String> {
    let args = json!({ "data_json": data_json, "filter_config_json": filter_config_json });
    run_python_bridge("apply_filter", args)
}

/// Serialize one bridge request; every argument stays a JSON value.
///
/// Precondition: `command` names a handler in `data_processor.tauri_bridge`;
/// an unknown command fails closed on the Python side.
fn bridge_request(command: &str, args: Value) -> Result<Vec<u8>, String> {
    serde_json::to_vec(&json!({ "command": command, "args": args }))
        .map_err(|e| format!("Failed to encode bridge request: {}", e))
}

/// Helper: run one bridge request and capture stdout.
///
/// Sets PYTHONPATH so that imports resolve without sys.path hacks.
/// Assumes the binary runs from the `src-tauri` directory (4 levels
/// below `src/`).
fn run_python_bridge(command: &str, args: Value) -> Result<String, String> {
    let request = bridge_request(command, args)?;
    let src_root = "../../../../src";
    let data_proc = "../../../../src/data_processing/data_processor/python";
    let pythonpath = format!("{}:{}", src_root, data_proc);

    let mut child = Command::new("python")
        .args(["-m", BRIDGE_MODULE])
        .env("PYTHONPATH", &pythonpath)
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn Python: {}", e))?;

    // Dropping the handle after the write closes stdin, so Python sees EOF.
    child
        .stdin
        .take()
        .ok_or_else(|| "Python stdin was not captured".to_string())?
        .write_all(&request)
        .map_err(|e| format!("Failed to send request to Python: {}", e))?;

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed to wait for Python: {}", e))?;

    if output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        Ok(stdout)
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(format!("Python error: {}", stderr))
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            compute_plot,
            compute_trendline,
            apply_filter,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOSTILE: [&str; 6] = [
        "single ' quote",
        "double \" quote",
        "back\\slash \\' \\n",
        "new\nline\r\n",
        "unicode \u{e9}\u{4e2d}\u{1f3cc}",
        "'); __import__('os').system('echo pwned'); ('",
    ];

    #[test]
    fn bridge_request_round_trips_hostile_strings() {
        for payload in HOSTILE {
            let bytes = bridge_request("compute_plot", json!({ "spec_json": payload })).unwrap();
            let decoded: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(decoded["command"], "compute_plot");
            assert_eq!(decoded["args"]["spec_json"], payload);
        }
    }
}
