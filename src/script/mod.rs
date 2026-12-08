//! Out-of-process Python scripting engine (`phasic-script/v1`).
//!
//! Always compiled with zero new Cargo dependencies and zero embedded CPython:
//! no Python process is ever spawned until the user explicitly triggers a run.

pub mod env;
pub mod params;
pub mod protocol;
pub mod runner;
pub mod sdk;
pub mod templates;
pub mod trust;

pub use env::{PythonEnv, PythonEnvConfig};
pub use params::{default_param_values, params_to_json, parse_script_params, ParamKind, ParamSpec, ParamValue};
pub use protocol::{
    AnnotationItem, ChannelDesc, GroupRangeDesc, MetricRow, ModelRequestMeta, ScriptMode,
    ScriptRequest, ScriptResponse, PROTOCOL_VERSION,
};
pub use runner::{
    kill_process_tree, run_script_blocking, shutdown_active_scripts, PythonModelWorker,
    RequestMeta, ScriptError, ScriptOutput, ScriptProgress, ScriptRunOpts,
};
